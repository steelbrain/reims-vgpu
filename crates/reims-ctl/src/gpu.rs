//! The host's GPUs a VM can be given.
//!
//! On Linux and Windows the library runs on Vulkan. Of the host's GPUs it opens the one the host's
//! user picked, else the only one, else the first in the runtime's order of kinds, discrete
//! before integrated; it times none (reims-vgpu-vulkan's `device_choice`). The
//! list comes from asking each driver's manifest (an ICD JSON file) in a child process
//! (`reims-ctl __vulkan-probe`), so a driver that hangs or crashes costs only that one. The
//! manifests are the loader's: on Linux in its search paths, on Windows in the registry, and those
//! alone that the user's `VK_DRIVER_FILES` names, where it is set ([`icd_files`]).
//!
//! **A VM's GPU.** A GPU picked from the list is named by its vendor and device IDs, in
//! `MESA_VK_DEVICE_SELECT` and `VK_LOADER_DEVICE_SELECT` ([`crate::vm::Gpu::select`]): both list
//! that GPU first without hiding the others, and the library opens the one they name. Its window
//! presents from that GPU, the process's one device, wherever the desktop composites it: where
//! that is another GPU, each frame crosses to it through the window system (reims-vgpu's
//! `graphics/rt_window.rs`). Mesa's device-select layer reads the first; it sorts the GPUs after
//! the loader does and puts its own default first, so the loader's variable alone leaves that
//! default first. The loader reads the second, on a host without the layer. **Measured** on a host
//! with an RTX 3090 and a Radeon 780M (loader 1.4.363, Mesa 26.2.6's layer, 2026-11-14): the
//! loader's variable alone listed the 780M first, the layer's variable or both the 3090, and
//! both `10005:0` lavapipe. **Read** in the loader's v1.3.204 source: it reads
//! `VK_LOADER_DEVICE_SELECT`.
//!
//! **Its driver alone is loaded.** Which GPU is picked stays those variables' work, and the loader
//! is told to load that GPU's driver and no other (`VK_DRIVER_FILES`), as it would otherwise start
//! every driver installed on the host before QEMU makes its device, and a driver installed for a
//! GPU that is not there, or asleep, can take seconds to say so. The library opens one device, the
//! pick, and makes none on the desktop's GPU, so no other driver is of use to it. Each start asks
//! the manifest again first, in a child process as the list does ([`own_driver`]): only where the
//! loader, given it alone, finds the picked GPU and no other driver's is it limited. So a manifest
//! that moved, one the GPU was found past, and a loader that ignores the variable all start as
//! before, with every driver, as does a VM whose own variables, or the user's, name drivers or a
//! GPU ([`names_drivers`]). A GPU the library cannot use, which the list does not tell, is passed
//! over for another only where every driver is loaded, so a start on which the library opened none
//! runs once more so (`crate::runtime::every_driver_after`).
//! A driver can take longer to answer than the rest of a start takes before QEMU, so the start
//! asks first of all and works on meanwhile (`crate::runtime::AskedDriver`). **Measured**
//! (2026-12-22, five runs each): the child process took 105 to 117 ms for an RTX 2080, 24 ms for a
//! Radeon 780M and 13 ms for an Iris Xe. A warm start then took 1.27 s, against 1.31 s with every
//! driver, on the RTX 2080, 0.94 against 1.04 s on the 780M, and 0.65 against 3.1 s on the Iris Xe
//! (2026-12-23, medians of eight each).
//!
//! **A VM whose GPU is Automatic**, as a create leaves it, loads every driver, as the library is to
//! choose among all the host's GPUs, but for one: NVIDIA's own, on an x86-64 Linux host with no GPU
//! of NVIDIA's but one vfio-pci holds for a VM ([`without_nvidia`]). There it takes 1.3 to 1.8 s to
//! say that it has none, running its `nvidia-modprobe` six times; each other driver installed on
//! that host took 6 to 40 ms (**measured** 2026-12-27, `vulkaninfo --summary` with each manifest
//! alone). **Measured** on that host the same day, 10 starts each, alternated, the host busy with
//! other jobs: the library's list of devices took 0.03 s without NVIDIA's driver, against 0.63 s
//! with every driver, and a start 0.74 against 1.33 s (medians). Each start looks at the host's PCI
//! devices anew, so a card added later is found at the next start, and nothing is remembered. A GPU
//! that sleeps counts and sleeps on (**measured**: nine suspended PCI devices stayed so, their
//! active time unchanged, as these files of theirs were read). The loader is told by
//! `VK_LOADER_DRIVERS_DISABLE`, which it matches with the manifests' file names, from 1.3.234 on
//! (**read** in its documentation); an older one loads every driver.
//!
//! A window on a desktop another vendor's GPU draws presents from the pick too, and the window
//! system carries each image across. Measured with the pick's driver alone: an RTX 3090's window
//! under a Wayland compositor on a Radeon 780M (docs/graphics-kext/design.md, 2026-11-14). Read
//! from the library's code and not run: X11 there, and a Mesa GPU's window on an NVIDIA GPU's
//! desktop.
//! **Measured** from the lab's logs (2026-12-22): on a host with an Iris Xe and NVIDIA's driver
//! installed with no such GPU, the library's list of devices took 0.00 to 0.02 s with Intel's
//! manifest alone (33 starts) and 1.49 to 2.46 s with every driver (19 starts).
//!
//! The loader is limited to the GPU's driver's manifest instead (`VK_DRIVER_FILES`, and, where
//! that driver drives several GPUs, the PCI device ID, `VK_LOADER_DEVICE_ID_FILTER`) where IDs
//! cannot name the pick ([`GpuInfo::to_config`]):
//! - a CPU implementation such as lavapipe, which keeps every GPU's driver out of the VM's
//!   process;
//! - a GPU another manifest reaches too (RADV and AMDVLK on one card): its IDs do not say which
//!   driver;
//! - a manifest given by its path (`--gpu FILE.json`), which may be a driver outside the
//!   loader's search paths, or a second driver for a GPU the loader reaches by its own.
//!
//! **Two GPUs of the same IDs.** Two cards of one model have the same vendor and device IDs and
//! one driver's manifest, so those name neither. The probe reads each GPU's PCI address where its
//! driver lists `VK_EXT_pci_bus_info` ([`GpuInfo::pci`]), the list keeps each address apart
//! ([`from_probes`]), and such a GPU ([`GpuInfo::twin`]) is picked by its address: `DRI_PRIME=
//! pci-0000_02_00_0`, which Mesa's device-select layer reads (Mesa's documentation of
//! `DRI_PRIME`), and so does the library itself, on every OS (reims-vgpu-vulkan's
//! `device_choice`), with `VK_LOADER_DEVICE_SELECT` for its IDs and no `MESA_VK_DEVICE_SELECT`,
//! which the library reads before `DRI_PRIME` and whose IDs name the first of the two in the
//! loader's order ([`crate::vm::Gpu::pci`]).
//! **Seen** in a user's report: a host with two cards of one model listed one GPU, and its VM
//! could be given the second only through a variable of the user's own.
//!
//! **A probe past its manifest.** A manifest names one driver, so a probe that finds GPUs of
//! several drivers (by `VkPhysicalDeviceDriverProperties::driverID`, else by vendor) shows a
//! loader that did not keep to it, nor would keep a VM's process to it: its GPUs are named by
//! their IDs alone ([`GpuInfo::past_manifest`]), and one another manifest's probe found is listed
//! from that probe. **Seen** in a user's report from a Windows host with an Intel GPU and a GTX
//! 1650 Ti: the probe of Intel's manifest found both GPUs, so the GTX was saved under that
//! manifest, and QEMU's run limited to it found both too. Why is not confirmed; a loader that
//! ignores `VK_DRIVER_FILES` in an elevated process would do it. The library reads
//! `MESA_VK_DEVICE_SELECT` itself (reims-vgpu-vulkan's `device_choice`), so IDs name the pick
//! wherever the loader runs. A VM an older reims-ctl gave a GPU so, under a manifest whose probe
//! now goes past it, is named by that GPU's IDs once ([`crate::migrate`], migration 6).
//!
//! **Honeykrisp's option.** Mesa's Vulkan driver for Apple's GPUs reports
//! `vertexPipelineStoresAndAtomics`, which the library's GPU check asks for, only with an option
//! of its own on, off by default. Mesa reads its drivers' options from the environment too, by
//! their names, as a Vulkan instance is made. So on arm64 Linux, where that driver runs, QEMU and
//! the probe are given it, whatever the host's driver ([`driver_option`]): a driver without the
//! option reads no variable of its name. **Read** in Mesa 26.2.7's source (`hk_drirc_gen.py`,
//! `hk_physical_device.c`, `xmlconfig.c`'s `driParseOptionInfo`). **Measured** by a contributor
//! on an M1 Pro (Mesa 26.2.7, 2026-11-24): `vulkaninfo` gives the feature false, and true with
//! the option set.
//!
//! **A VM's driver at its start.** The manifest a VM's settings name is a remembered answer, not
//! the host's: a driver update can move it. On Windows a GPU driver's manifest is in the
//! DriverStore, in a directory whose name carries a hash, which an update replaces, removing the
//! old one: a user's VM named Intel's manifest there by its path, and after an update of the
//! GPU's driver every start ended with "vkCreateInstance failed: Unable to find a Vulkan driver".
//! A VM's settings get such a path from a reims-ctl before migration 5's, a pick
//! by manifest (a CPU implementation, a GPU two drivers reach), `--gpu FILE.json`, or a copy of
//! another VM's settings. So each start of a VM whose GPU is named by its manifest alone asks the
//! host's manifests again, as the list does, before QEMU runs, and finds the GPU of its name and
//! device ID through a manifest of the stored one's file name ([`refind`]): where the stored one
//! is gone or offers it no more, the settings name the one that does, saved, and the start says
//! so; where none does, the start ends there, naming the GPU and how to pick another
//! ([`crate::runtime`], `refind_gpu`). QEMU's command as `reims-ctl command` prints it names
//! the manifest so found, and saves nothing (`as_started`). A manifest given by its path and
//! nothing else has nothing to find again by: a start ends where the file is gone. Migrations 5
//! and 6 match a manifest by its whole path, once, at an update; they do not see a path that
//! moved.

use crate::host::{Arch, Host, Os};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct GpuInfo {
    pub name: String,
    pub vendor_id: u32,
    pub device_id: u32,
    /// discrete, integrated, virtual, cpu or other.
    pub kind: String,
    pub driver_file: PathBuf,
    /// Whether another GPU shares the driver (the device ID then picks it).
    #[serde(default)]
    pub shares_driver: bool,
    /// Whether another manifest reaches a GPU of the same vendor and device IDs.
    #[serde(default)]
    pub shares_ids: bool,
    /// The driver's `VkDriverId`, where it says (Vulkan 1.2): 0 where it does not.
    #[serde(default)]
    pub driver_id: u32,
    /// Whether the probe of [`GpuInfo::driver_file`] found GPUs of other drivers too, so that
    /// manifest is not known to be this GPU's (the module doc): only its IDs name it.
    #[serde(default)]
    pub past_manifest: bool,
    /// The driver's version as Vulkan gives it (`VkPhysicalDeviceProperties::driverVersion`),
    /// raw: how it encodes a version is each vendor's own.
    #[serde(default)]
    pub driver_version: u32,
    /// The driver's own name and version text (`VkPhysicalDeviceDriverProperties`'
    /// `driverName` and `driverInfo`), where it says (Vulkan 1.2): empty where it does not.
    #[serde(default)]
    pub driver_name: String,
    #[serde(default)]
    pub driver_info: String,
    /// Its PCI address, `0000:02:00.0`, where the driver lists `VK_EXT_pci_bus_info`: none where
    /// it does not.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pci: Option<String>,
    /// Whether another GPU of the list has its vendor and device IDs at another PCI address, so
    /// that only its address names it (the module doc, "Two GPUs of the same IDs").
    #[serde(default)]
    pub twin: bool,
}

/// The option, and its value, with which Honeykrisp reports `vertexPipelineStoresAndAtomics`.
const HONEYKRISP_VERTEX_STORES: (&str, &str) = ("hk_enable_vertex_pipeline_stores_atomics", "true");

/// The variable, and its value, that a process opening the GPUs of `host` is given for a driver of
/// theirs (the module doc, "Honeykrisp's option"): QEMU and the probe, on arm64 Linux. None where
/// `named` says the environment it inherits has the variable, whose value then stands.
pub fn driver_option(
    host: Host,
    named: impl Fn(&str) -> bool,
) -> Option<(&'static str, &'static str)> {
    let arm64_linux = host.os == Os::Linux && host.arch == Arch::Aarch64;
    (arm64_linux && !named(HONEYKRISP_VERTEX_STORES.0)).then_some(HONEYKRISP_VERTEX_STORES)
}

/// Whether this process's environment, which QEMU and the probe inherit, has the variable `name`.
pub fn in_environment(name: &str) -> bool {
    std::env::var_os(name).is_some()
}

impl GpuInfo {
    /// Whether what it holds is in the host's RAM: an integrated GPU, and a CPU implementation.
    fn shares_ram(&self) -> bool {
        matches!(self.kind.as_str(), "integrated" | "cpu")
    }

    /// Whether the settings `g` name it, or name none.
    fn is_named_by(&self, g: &crate::vm::Gpu) -> bool {
        let at = g.pci.is_none() || g.pci == self.pci;
        at && match g.selected() {
            Ok(Some(ids)) => ids == (self.vendor_id, self.device_id),
            _ => {
                g.driver_file
                    .as_deref()
                    .is_none_or(|f| file_name(f) == file_name(&self.driver_file))
                    && g.name.as_ref().is_none_or(|n| n == &self.name)
                    && g.device_id.is_none_or(|id| id == self.device_id)
            }
        }
    }

    pub fn label(&self) -> String {
        if self.past_manifest {
            return format!("{} ({})", self.name, self.kind);
        }
        let file = self
            .driver_file
            .file_name()
            .map(|f| f.to_string_lossy().into_owned())
            .unwrap_or_default();
        match (self.twin, &self.pci) {
            (true, Some(pci)) => format!("{} ({}, {file}, at {pci})", self.name, self.kind),
            _ => format!("{} ({}, {file})", self.name, self.kind),
        }
    }

    /// The VM's settings for this GPU: named by its IDs, unless it is a CPU implementation or
    /// another manifest reaches a GPU of the same IDs, which its driver's manifest names alone;
    /// by its IDs wherever its probe went past its manifest (the module doc); and by its PCI
    /// address too where another GPU of the list has its IDs.
    pub fn to_config(&self) -> crate::vm::Gpu {
        let by_ids = self.past_manifest || (self.kind != "cpu" && !self.shares_ids);
        crate::vm::Gpu {
            driver_file: Some(self.driver_file.clone()),
            device_id: self.shares_driver.then_some(self.device_id),
            select: by_ids.then(|| format!("{:04x}:{:04x}", self.vendor_id, self.device_id)),
            pci: self.pci.clone().filter(|_| self.twin),
            name: Some(self.name.clone()),
        }
    }
}

/// The loader's variable that names the drivers it reads alone, and its older name, which a loader
/// from 1.3.207 on reads where the first is not set.
const DRIVER_FILES: [&str; 2] = ["VK_DRIVER_FILES", "VK_ICD_FILENAMES"];

/// Which of [`DRIVER_FILES`] is set in the user's environment, and what it names: manifests, and
/// directories of them. A VM's own variables, and the driver a start limits QEMU to, are in QEMU's
/// environment, not in this one.
fn named_by_user() -> Option<(&'static str, std::ffi::OsString)> {
    let set = |v| Some((v, std::env::var_os(v).filter(|named| !named.is_empty())?));
    DRIVER_FILES.into_iter().find_map(set)
}

/// The Vulkan driver manifests the loader would read, in its order: those the user's environment
/// names, and no other, or those installed.
pub fn icd_files() -> Vec<PathBuf> {
    let Some((_, named)) = named_by_user() else {
        return installed_icd_files();
    };
    std::env::split_paths(&named)
        .filter(|p| !p.as_os_str().is_empty())
        .flat_map(|p| {
            if p.is_dir() {
                manifests_in(&p)
            } else {
                vec![p]
            }
        })
        .collect()
}

/// What to say where no GPU was found and the user's environment names the drivers to look at.
pub fn named_note() -> Option<String> {
    let (variable, named) = named_by_user()?;
    Some(format!(
        "{variable} is set, so only the Vulkan drivers it names are looked at: {}. Unset it to \
         look at every driver installed",
        named.to_string_lossy()
    ))
}

/// Why no GPU was found where a driver may have one: this account may not open it
/// ([`crate::runtime::closed_render_node`]), or the user's environment leaves its driver out
/// ([`named_note`]).
pub fn why_none() -> Option<String> {
    crate::runtime::closed_render_node().or_else(named_note)
}

/// The manifests in `dir`, by name.
fn manifests_in(dir: &Path) -> Vec<PathBuf> {
    let mut here: Vec<PathBuf> = (std::fs::read_dir(dir).into_iter().flatten().flatten())
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|e| e == "json"))
        .collect();
    here.sort();
    here
}

/// The Vulkan driver manifests installed, in the loader's search order (the Khronos loader's
/// Windows registry keys, [`crate::os::vulkan_driver_files`]).
#[cfg(windows)]
fn installed_icd_files() -> Vec<PathBuf> {
    crate::os::vulkan_driver_files()
}

/// The Vulkan driver manifests installed, in the loader's search order (the Khronos loader's Linux
/// search paths).
#[cfg(not(windows))]
fn installed_icd_files() -> Vec<PathBuf> {
    let home = crate::paths::home();
    let env_list = |var: &str, default: &str| -> Vec<PathBuf> {
        std::env::var(var)
            .ok()
            .filter(|v| !v.is_empty())
            .unwrap_or_else(|| default.to_string())
            .split(':')
            .filter(|s| !s.is_empty())
            .map(PathBuf::from)
            .collect()
    };
    let mut dirs = Vec::new();
    dirs.push(
        std::env::var_os("XDG_CONFIG_HOME")
            .map(PathBuf::from)
            .unwrap_or_else(|| home.join(".config")),
    );
    dirs.extend(env_list("XDG_CONFIG_DIRS", "/etc/xdg"));
    dirs.push("/etc".into());
    dirs.push(
        std::env::var_os("XDG_DATA_HOME")
            .map(PathBuf::from)
            .unwrap_or_else(|| home.join(".local/share")),
    );
    dirs.extend(env_list("XDG_DATA_DIRS", "/usr/local/share:/usr/share"));
    let mut files = Vec::new();
    for d in dirs {
        for p in manifests_in(&d.join("vulkan/icd.d")) {
            if !files.contains(&p) {
                files.push(p);
            }
        }
    }
    files
}

/// The host's GPUs, each with the driver manifest that reaches it.
pub fn list() -> Vec<GpuInfo> {
    from_probes(probes())
}

/// What each driver's manifest's probe found, in the loader's order of manifests: the GPUs, each
/// with that manifest as its [`GpuInfo::driver_file`].
pub fn probes() -> Vec<Vec<GpuInfo>> {
    probes_of(icd_files())
}

/// [`probes`], with that of `kept`, the manifest a VM's settings name its GPU by, where the user's
/// environment names others alone: the VM's own pick goes before those, in QEMU too
/// ([`crate::qemu`]).
pub fn probes_with(kept: Option<&Path>) -> Vec<Vec<GpuInfo>> {
    let mut files = icd_files();
    if let Some(kept) = kept.filter(|k| named_by_user().is_some() && k.is_file())
        && !files.iter().any(|f| fold(f) == fold(kept))
    {
        files.push(kept.to_path_buf());
    }
    probes_of(files)
}

/// What each of `files`' probe found, in their order.
fn probes_of(files: Vec<PathBuf>) -> Vec<Vec<GpuInfo>> {
    if !cfg!(any(target_os = "linux", windows)) {
        return Vec::new();
    }
    let Ok(exe) = std::env::current_exe() else {
        return Vec::new();
    };
    let handles: Vec<_> = files
        .into_iter()
        .map(|file| {
            let exe = exe.clone();
            std::thread::spawn(move || probe(&exe, &file))
        })
        .collect();
    handles.into_iter().filter_map(|h| h.join().ok()).collect()
}

/// Whether `probe`, what one manifest's probe found, holds GPUs of several drivers (by
/// `driverID`, else by vendor), so it went past its manifest (the module doc).
pub fn went_past(probe: &[GpuInfo]) -> bool {
    let driver = |g: &GpuInfo| match g.driver_id {
        0 => (0, g.vendor_id),
        id => (id, 0),
    };
    probe.iter().any(|g| driver(g) != driver(&probe[0]))
}

/// The host's GPUs from each manifest's probe, in the loader's order of manifests: a probe that
/// found several drivers' GPUs marked [`GpuInfo::past_manifest`], and each GPU listed once,
/// discrete before integrated.
pub fn from_probes(probes: Vec<Vec<GpuInfo>>) -> Vec<GpuInfo> {
    let mut found: Vec<GpuInfo> = Vec::new();
    for mut probe in probes {
        let past = went_past(&probe);
        for g in &mut probe {
            g.past_manifest = past;
        }
        found.extend(probe);
    }
    // Those found through their own manifest first. One GPU can be reached through two manifests
    // (a 32-bit and a 64-bit one, say): keep the first. One found past its manifest is kept only
    // where none kept has its IDs, which alone name it. A GPU at another PCI address than one
    // kept is another GPU, whatever its IDs, name and manifest: two cards of one model.
    found.sort_by_key(|g| g.past_manifest);
    let mut gpus: Vec<GpuInfo> = Vec::new();
    for g in found {
        let ids = (g.vendor_id, g.device_id);
        let seen = gpus.iter().any(|k| {
            (k.vendor_id, k.device_id) == ids
                && !apart(k, &g)
                && (g.past_manifest
                    || (k.name == g.name && k.driver_file.file_name() == g.driver_file.file_name()))
        });
        if !seen {
            gpus.push(g);
        }
    }
    mark_shared(&mut gpus);
    let rank = |k: &str| match k {
        "discrete" => 0,
        "integrated" => 1,
        "virtual" => 2,
        "other" => 3,
        _ => 4,
    };
    gpus.sort_by_key(|g| rank(&g.kind));
    gpus
}

/// Whether `a` and `b` are at two PCI addresses, so two GPUs, where both drivers give one.
fn apart(a: &GpuInfo, b: &GpuInfo) -> bool {
    matches!((&a.pci, &b.pci), (Some(x), Some(y)) if x != y)
}

/// Marks each of `gpus` that shares its driver with another ([`GpuInfo::shares_driver`]), each
/// whose IDs another manifest reaches too ([`GpuInfo::shares_ids`]), and each whose IDs another
/// GPU at another PCI address has ([`GpuInfo::twin`]).
fn mark_shared(gpus: &mut [GpuInfo]) {
    let shared: Vec<(bool, bool, bool)> = gpus
        .iter()
        .map(|g| {
            let others = || gpus.iter().filter(|o| !std::ptr::eq(*o, g));
            let ids = (g.vendor_id, g.device_id);
            let same_ids = |o: &GpuInfo| (o.vendor_id, o.device_id) == ids;
            (
                others().any(|o| o.driver_file == g.driver_file),
                others().any(|o| o.driver_file != g.driver_file && same_ids(o) && !apart(o, g)),
                others().any(|o| same_ids(o) && apart(o, g)),
            )
        })
        .collect();
    for (g, (driver, ids, twin)) in gpus.iter_mut().zip(shared) {
        g.shares_driver = driver;
        g.shares_ids = ids;
        g.twin = twin;
    }
}

/// The program of the library's beside QEMU, its argument that lists the host's Vulkan devices by
/// the library's own check, and the line that ends a whole list. They are the library's names
/// (reims-vgpu-vulkan's `rt_platform::device::device_lines`), whose tests hold these to them.
const HELPER: &str = "reims-vgpu-compile";
const LIST_DEVICES: &str = "devices";
const LISTED: &str = "listed";

/// How long the library's check may take: a driver that hangs costs no more of what asks it.
const CHECK_WAIT: std::time::Duration = std::time::Duration::from_secs(5);

/// A Vulkan device of the host's as the library's check has it ([`checked`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Checked {
    pub name: String,
    /// Whether it is a CPU implementation, such as llvmpipe.
    pub cpu: bool,
    /// What it lacks of what the library asks of a device: nothing where a VM can run on it.
    pub lacks: Vec<String>,
}

/// The host's Vulkan devices by the check the library makes as it opens one, asked of its program
/// beside `qemu`, which makes no device. None off Linux and Windows, and where the program is not
/// there, is of a build without the list, fails or takes longer than [`CHECK_WAIT`].
pub fn checked(qemu: &Path) -> Option<Vec<Checked>> {
    use std::process::{Command, Stdio};
    if !cfg!(any(target_os = "linux", windows)) {
        return None;
    }
    let program = qemu.with_file_name(format!("{HELPER}{}", std::env::consts::EXE_SUFFIX));
    let child = Command::new(program)
        .arg(LIST_DEVICES)
        .envs(driver_option(Host::current(), in_environment))
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .ok()?;
    checked_in(&said_by(child, CHECK_WAIT)?)
}

/// The devices `said`, the library's program's list, names; None where it is not whole.
fn checked_in(said: &str) -> Option<Vec<Checked>> {
    let list = said.strip_suffix('\n')?.strip_suffix(LISTED)?;
    if !list.is_empty() && !list.ends_with('\n') {
        return None;
    }
    let device = |line: &str| {
        let mut parts = line.split('\t').map(str::to_string);
        Some(Checked {
            cpu: parts.next()? == "cpu",
            name: parts.next()?,
            lacks: parts.collect(),
        })
    };
    list.lines().map(device).collect()
}

/// Why no VM can run on a GPU of the host's as it is, where `devices` ([`checked`]) hold none that
/// can, with the CPU implementation a VM runs on instead, if there is one. `closed` says so of a
/// GPU that `devices` lack though it may be there ([`why_none`]).
pub fn no_usable_gpu(
    devices: &[Checked],
    closed: fn() -> Option<String>,
) -> Option<(String, Option<&str>)> {
    let usable = |cpu| devices.iter().find(|d| d.cpu == cpu && d.lacks.is_empty());
    if usable(false).is_some() {
        return None;
    }
    let lacking: Vec<String> = (devices.iter().filter(|d| !d.cpu))
        .map(|d| {
            let more = match d.lacks.len().saturating_sub(MOST_NAMED) {
                0 => String::new(),
                n => format!(" and {n} more"),
            };
            let named = d.lacks.iter().take(MOST_NAMED).cloned();
            let named = named.collect::<Vec<_>>().join(", ");
            format!("{} lacks what VMs need ({named}{more})", d.name)
        })
        .collect();
    let why = if lacking.is_empty() {
        closed().unwrap_or_else(|| {
            format!(
                "no GPU with a Vulkan driver was found. Install your GPU's own driver{}, or restart \
                 if you have just updated it",
                crate::install::vulkan_driver_note()
            )
        })
    } else {
        format!("{}. A newer driver may have it", lacking.join("; "))
    };
    Some((why, usable(true).map(|d| d.name.as_str())))
}

/// How many of the things a GPU lacks [`no_usable_gpu`] names.
const MOST_NAMED: usize = 3;

/// What a create says of `name` before its download, which can be 25 GB, where no GPU of `devices`
/// ([`checked`]) can run it; `closed` as in [`no_usable_gpu`].
pub fn no_gpu_note(
    name: &str,
    devices: &[Checked],
    closed: fn() -> Option<String>,
) -> Option<String> {
    Some(match no_usable_gpu(devices, closed)? {
        (why, None) => format!("{name} won't start on this computer as it is: {why}"),
        (mut why, Some(cpu)) => {
            if let Some(first) = why.get_mut(..1) {
                first.make_ascii_uppercase();
            }
            // llvmpipe's name goes on with its version, in parentheses of its own.
            let cpu = cpu.split(" (").next().unwrap_or(cpu);
            format!(
                "{name} will be very slow on this computer as it is: no GPU can be used, so the \
                 CPU draws its picture ({cpu}). {why}"
            )
        }
    })
}

/// How long a probe of one driver may take.
const PROBE_WAIT: std::time::Duration = std::time::Duration::from_secs(15);

/// What `child` writes to its piped output up to an empty line, or until it closes it; None where
/// it takes longer than `wait`, and is killed. A child that has written the empty line is not
/// waited for, as [`probe_main`]'s then only lets go of its driver: a thread takes its end.
fn said_by(mut child: std::process::Child, wait: std::time::Duration) -> Option<String> {
    use std::io::BufRead;
    let out = child.stdout.take()?;
    let (tell, told) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let lines = std::io::BufReader::new(out).lines().map_while(Result::ok);
        let said: String = (lines.take_while(|l| !l.is_empty()))
            .flat_map(|l| [l, "\n".to_string()])
            .collect();
        let _ = tell.send(said);
    });
    let said = told.recv_timeout(wait).ok();
    if said.is_none() {
        let _ = child.kill();
    }
    crate::ask::reap(child);
    said
}

fn probe(exe: &Path, file: &Path) -> Vec<GpuInfo> {
    use std::process::{Command, Stdio};
    let child = Command::new(exe)
        .arg("__vulkan-probe")
        .env("VK_DRIVER_FILES", file)
        .env("VK_ICD_FILENAMES", file)
        .env("VK_LOADER_LAYERS_DISABLE", "~all~")
        .env_remove("VK_LOADER_DEVICE_ID_FILTER")
        .envs(driver_option(Host::current(), in_environment))
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn();
    let said = child.ok().and_then(|child| said_by(child, PROBE_WAIT));
    let out = said.unwrap_or_default();
    out.lines()
        .filter_map(|l| serde_json::from_str::<GpuInfo>(l).ok())
        .map(|mut g| {
            g.driver_file = file.to_path_buf();
            g
        })
        .collect()
}

/// `p` as one path to compare: Windows' paths are the same file whatever their case and
/// separators.
fn fold(p: &Path) -> String {
    let s = p.to_string_lossy();
    if cfg!(windows) {
        s.replace('/', "\\").to_lowercase()
    } else {
        s.into_owned()
    }
}

/// The file name of `p`, as [`fold`] gives it.
fn file_name(p: &Path) -> Option<String> {
    p.file_name().map(|n| fold(Path::new(n)))
}

/// Whether a VM's own variables or this process's environment say which Vulkan drivers QEMU's
/// loader loads, or the VM's own say which GPU the library opens: each then stands, and the
/// loader is not limited to the driver of the GPU the VM's settings name, which may not be that
/// GPU's.
pub fn names_drivers(vms: impl Fn(&str) -> bool, inherited: impl Fn(&str) -> bool) -> bool {
    const DRIVERS: [&str; 5] = [
        "VK_DRIVER_FILES",
        "VK_ICD_FILENAMES",
        "VK_ADD_DRIVER_FILES",
        "VK_LOADER_DRIVERS_SELECT",
        "VK_LOADER_DRIVERS_DISABLE",
    ];
    const PICKS: [&str; 3] = [
        "MESA_VK_DEVICE_SELECT",
        "DRI_PRIME",
        "VK_LOADER_DEVICE_SELECT",
    ];
    DRIVERS.iter().any(|v| vms(v) || inherited(v)) || PICKS.iter().any(|v| vms(v))
}

/// The manifest, of the host's `manifests`, that QEMU's loader is limited to for `g`, a VM's GPU
/// named by its IDs (the module doc, "Its driver alone is loaded"): the one `g`'s settings keep, or
/// another of its file name where that one moved, that finds that GPU and no other driver's when
/// `probe` asks it alone. None where none does, where `g` is not named by its IDs, and on a host
/// with one manifest, which has no other driver to leave out.
pub fn own_driver(
    g: &crate::vm::Gpu,
    manifests: &[PathBuf],
    probe: &dyn Fn(&Path) -> Vec<GpuInfo>,
) -> Option<PathBuf> {
    let ids = g.selected().ok()??;
    let kept = g.driver_file.as_deref()?;
    if manifests.len() < 2 {
        return None;
    }
    let mut named: Vec<&PathBuf> = (manifests.iter())
        .filter(|m| file_name(m) == file_name(kept))
        .collect();
    named.sort_by_key(|m| fold(m) != fold(kept));
    let finds = |m: &Path| {
        let found = probe(m);
        // Two GPUs of its IDs are told apart by their addresses, where the settings keep one.
        let it =
            |f: &GpuInfo| (f.vendor_id, f.device_id) == ids && (g.pci.is_none() || f.pci == g.pci);
        found.iter().any(it) && !went_past(&found)
    };
    named.into_iter().find(|m| finds(m)).cloned()
}

/// [`own_driver`] of `vm` as it starts on `host`, from the host's own manifests; none for a VM the
/// library gives no GPU, and where its variables or the user's name drivers ([`names_drivers`]).
pub fn driver_at_start(vm: &crate::vm::Vm, host: Host) -> Option<PathBuf> {
    let c = &vm.config;
    let named = names_drivers(|v| c.extra_env.contains_key(v), in_environment);
    if !c.graphics().library() || !c.profile.gpu_choice(host) || named {
        return None;
    }
    let exe = std::env::current_exe().ok()?;
    own_driver(&c.gpu, &icd_files(), &|m| probe(&exe, m))
}

/// The variable, and its value, that keeps the loader from NVIDIA's own driver, whose manifest is
/// `nvidia_icd.json` or `nvidia_icd.x86_64.json`. Mesa's for the same GPUs, NVK, is `nouveau_icd`,
/// and stays.
pub const WITHOUT_NVIDIA: (&str, &str) = ("VK_LOADER_DRIVERS_DISABLE", "*nvidia*");

/// Whether `vm`, as it starts on `host`, leaves its GPU to the library and NVIDIA's own driver has
/// none to offer there ([`WITHOUT_NVIDIA`]; the module doc, "A VM whose GPU is Automatic").
pub fn without_nvidia(vm: &crate::vm::Vm, host: Host) -> bool {
    without_nvidia_in(vm, host, in_environment, Path::new("/"))
}

/// [`without_nvidia`] on a host whose files are under `root`, in an environment that has the
/// variables `inherited` says. Not where the VM's variables or the user's name drivers or a GPU
/// ([`names_drivers`]), nor off x86-64 Linux: on arm64 that driver has GPUs that are no PCI
/// devices, and Windows lists the drivers of the GPUs it has.
fn without_nvidia_in(
    vm: &crate::vm::Vm,
    host: Host,
    inherited: impl Fn(&str) -> bool,
    root: &Path,
) -> bool {
    let c = &vm.config;
    let automatic = c.gpu.select.is_none() && c.gpu.driver_file.is_none() && c.gpu.pci.is_none();
    automatic
        && c.graphics().library()
        && c.profile.gpu_choice(host)
        && (host.os, host.arch) == (Os::Linux, Arch::X86_64)
        && !names_drivers(|v| c.extra_env.contains_key(v) || inherited(v), |_| false)
        && no_nvidia_gpu(root)
}

/// Whether the host under `root` has PCI devices and none of them is a GPU of NVIDIA's, but for one
/// that vfio-pci holds, to hand it to a VM. One that sleeps is among them, and reading these files
/// does not wake it. With one held by any other driver, or by none, every driver is loaded.
fn no_nvidia_gpu(root: &Path) -> bool {
    let Ok(devices) = std::fs::read_dir(root.join("sys/bus/pci/devices")) else {
        return false;
    };
    let mut any = false;
    for device in devices.flatten() {
        let dir = device.path();
        let is = |file: &str, starts: &str| match std::fs::read_to_string(dir.join(file)) {
            Ok(said) => said.starts_with(starts),
            // One that can't be read may be it.
            Err(_) => true,
        };
        any = true;
        if is("vendor", "0x10de") && is("class", "0x03") {
            let driver = std::fs::read_link(dir.join("driver")).ok();
            if driver.as_deref().and_then(Path::file_name) != Some("vfio-pci".as_ref()) {
                return false;
            }
        }
    }
    any
}

/// Whether the GPU that `vm` runs on, on `host`, holds the guest's graphics in the host's RAM: a
/// Mac's does, and elsewhere what `list` ([`list`]) says of the one its settings name, or, left
/// to the library, of the first. False where that is not known: a GPU the list has not, and a VM
/// whose own variables name another ([`names_drivers`]).
pub fn shares_ram(vm: &crate::vm::Vm, host: Host, list: &dyn Fn() -> Vec<GpuInfo>) -> bool {
    let c = &vm.config;
    if !c.graphics().library() {
        return false;
    }
    if !c.profile.gpu_choice(host) {
        return host.os == Os::Mac;
    }
    if names_drivers(|v| c.extra_env.contains_key(v), |_| false) {
        return false;
    }
    let gpus = list();
    let on = gpus.iter().find(|g| g.is_named_by(&c.gpu));
    on.is_some_and(GpuInfo::shares_ram)
}

/// Where the driver of a VM's GPU named by its manifest alone ([`crate::vm::Gpu::select`] none)
/// is now, by [`refind`].
#[derive(Debug, PartialEq)]
pub enum Driver {
    /// The stored manifest still offers the GPU.
    Kept,
    /// The stored manifest is gone or offers the GPU no more, and another of the same file name
    /// offers it: as after a driver update on Windows, which puts the driver in a new directory
    /// of the DriverStore, whose name carries a hash, and removes the old one.
    Moved(PathBuf),
    /// No manifest offers it.
    Gone,
}

/// Where the driver of `g`, a VM's GPU named by its manifest ([`crate::vm::Gpu::driver_file`])
/// and name with no IDs, is in what the host's manifests' `probes` found now (in the loader's
/// order, [`probes`]): a GPU of `g`'s name and device ID (where it keeps one), through a manifest
/// of the stored one's file name, the stored one first. The stored path is a remembered answer:
/// the host's list says where the driver is (the module doc, "A VM's driver at its start").
pub fn refind(g: &crate::vm::Gpu, probes: &[Vec<GpuInfo>]) -> Driver {
    let (Some(file), Some(name)) = (&g.driver_file, &g.name) else {
        return Driver::Kept;
    };
    let offering: Vec<&GpuInfo> = (probes.iter().flatten())
        .filter(|f| {
            &f.name == name
                && g.device_id.is_none_or(|id| id == f.device_id)
                && file_name(&f.driver_file) == file_name(file)
        })
        .collect();
    if offering.iter().any(|f| fold(&f.driver_file) == fold(file)) {
        return Driver::Kept;
    }
    match offering.first() {
        Some(f) => Driver::Moved(f.driver_file.clone()),
        None => Driver::Gone,
    }
}

/// `reims-ctl __vulkan-probe`: one JSON line per physical device the loader finds, then an empty
/// line, before it lets go of the drivers, which its reader does not wait for ([`said_by`]).
#[cfg(any(target_os = "linux", windows))]
pub fn probe_main() -> i32 {
    use ash::vk;
    // SAFETY: loads the system's Vulkan loader; the calls below follow the API's rules.
    unsafe {
        let Ok(entry) = ash::Entry::load() else {
            return 1;
        };
        let app = vk::ApplicationInfo::default().api_version(vk::make_api_version(0, 1, 2, 0));
        let ci = vk::InstanceCreateInfo::default().application_info(&app);
        let Ok(instance) = entry.create_instance(&ci, None) else {
            return 1;
        };
        if let Ok(devices) = instance.enumerate_physical_devices() {
            for pd in devices {
                let p = instance.get_physical_device_properties(pd);
                let name = p
                    .device_name_as_c_str()
                    .map(|c| c.to_string_lossy().into_owned())
                    .unwrap_or_default();
                let kind = match p.device_type {
                    vk::PhysicalDeviceType::DISCRETE_GPU => "discrete",
                    vk::PhysicalDeviceType::INTEGRATED_GPU => "integrated",
                    vk::PhysicalDeviceType::VIRTUAL_GPU => "virtual",
                    vk::PhysicalDeviceType::CPU => "cpu",
                    _ => "other",
                };
                // VkPhysicalDeviceDriverProperties is Vulkan 1.2's.
                let v = p.api_version;
                let text = |c: &std::ffi::CStr| c.to_string_lossy().into_owned();
                let says_driver = vk::api_version_major(v) > 1 || vk::api_version_minor(v) >= 2;
                let (driver_id, driver_name, driver_info) = if says_driver {
                    let mut driver = vk::PhysicalDeviceDriverProperties::default();
                    let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut driver);
                    instance.get_physical_device_properties2(pd, &mut p2);
                    (
                        driver.driver_id.as_raw() as u32,
                        driver.driver_name_as_c_str().map(text).unwrap_or_default(),
                        driver.driver_info_as_c_str().map(text).unwrap_or_default(),
                    )
                } else {
                    (0, String::new(), String::new())
                };
                let info = GpuInfo {
                    name,
                    vendor_id: p.vendor_id,
                    device_id: p.device_id,
                    kind: kind.into(),
                    driver_file: PathBuf::new(),
                    shares_driver: false,
                    shares_ids: false,
                    driver_id,
                    past_manifest: false,
                    driver_version: p.driver_version,
                    driver_name,
                    driver_info,
                    pci: pci_address(&instance, pd),
                    twin: false,
                };
                println!("{}", serde_json::to_string(&info).unwrap());
            }
        }
        println!();
        instance.destroy_instance(None);
    }
    0
}

/// `pd`'s PCI address, `0000:02:00.0`, where its driver lists `VK_EXT_pci_bus_info`.
#[cfg(any(target_os = "linux", windows))]
fn pci_address(instance: &ash::Instance, pd: ash::vk::PhysicalDevice) -> Option<String> {
    use ash::vk;
    // SAFETY: `pd` is the instance's; the structures live across each call.
    unsafe {
        let name = ash::ext::pci_bus_info::NAME;
        let lists = instance
            .enumerate_device_extension_properties(pd)
            .ok()?
            .iter()
            .any(|e| e.extension_name_as_c_str() == Ok(name));
        if !lists {
            return None;
        }
        let mut bus = vk::PhysicalDevicePCIBusInfoPropertiesEXT::default();
        let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut bus);
        instance.get_physical_device_properties2(pd, &mut p2);
        Some(format!(
            "{:04x}:{:02x}:{:02x}.{:x}",
            bus.pci_domain, bus.pci_bus, bus.pci_device, bus.pci_function
        ))
    }
}

#[cfg(not(any(target_os = "linux", windows)))]
pub fn probe_main() -> i32 {
    1
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub(crate) fn gpu(name: &str, ids: (u32, u32), kind: &str, file: &str) -> GpuInfo {
        GpuInfo {
            name: name.into(),
            vendor_id: ids.0,
            device_id: ids.1,
            kind: kind.into(),
            driver_file: file.into(),
            shares_driver: false,
            shares_ids: false,
            driver_id: 0,
            past_manifest: false,
            driver_version: 0,
            driver_name: String::new(),
            driver_info: String::new(),
            pci: None,
            twin: false,
        }
    }

    /// A host's PCI device `at` under `root`: its vendor, class and driver, as sysfs gives them.
    #[cfg(unix)]
    fn put_pci(root: &Path, at: &str, vendor: &str, class: &str, driver: Option<&str>) {
        let dir = root.join("sys/bus/pci/devices").join(at);
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("vendor"), format!("{vendor}\n")).unwrap();
        std::fs::write(dir.join("class"), format!("{class}\n")).unwrap();
        if let Some(d) = driver {
            let to = format!("../../../bus/pci/drivers/{d}");
            std::os::unix::fs::symlink(to, dir.join("driver")).unwrap();
        }
    }

    /// NVIDIA's own driver is left out only where the host has no GPU of NVIDIA's but one held for
    /// a VM: with a card its module drives, or that no driver does yet, it is loaded, and so it is
    /// with one nouveau or nova drives, and where the host's PCI devices can't be told. NVIDIA's
    /// sound device is no GPU.
    #[test]
    #[cfg(unix)]
    fn nvidias_driver_is_left_out_only_where_the_host_has_no_gpu_for_it() {
        let env = crate::testenv::Env::new("no-nvidia-gpu");
        let root = &env.root;
        assert!(!no_nvidia_gpu(root), "no sysfs");
        std::fs::create_dir_all(root.join("sys/bus/pci/devices")).unwrap();
        assert!(!no_nvidia_gpu(root), "no PCI devices");
        put_pci(root, "0000:00:02.0", "0x8086", "0x030000", Some("i915"));
        put_pci(
            root,
            "0000:01:00.1",
            "0x10de",
            "0x040300",
            Some("snd_hda_intel"),
        );
        assert!(no_nvidia_gpu(root));
        for (class, driver, left_out) in [
            ("0x030000", Some("nvidia"), false),
            ("0x030200", Some("nvidia"), false),
            ("0x030000", None, false),
            ("0x030000", Some("nouveau"), false),
            ("0x030000", Some("NovaCore"), false),
            ("0x030000", Some("vfio-pci"), true),
        ] {
            put_pci(root, "0000:01:00.0", "0x10de", class, driver);
            assert_eq!(no_nvidia_gpu(root), left_out, "{class} {driver:?}");
        }
        // One held for a VM beside one its module drives.
        put_pci(root, "0000:02:00.0", "0x10de", "0x030000", Some("nvidia"));
        assert!(!no_nvidia_gpu(root));
        // Mesa's driver for NVIDIA's GPUs stays whatever the start leaves out.
        let kept = "nouveau_icd.x86_64.json";
        assert!(!kept.contains(WITHOUT_NVIDIA.1.trim_matches('*')));
    }

    /// A start leaves NVIDIA's driver out for a VM whose GPU is Automatic alone, on x86-64 Linux,
    /// and not where the VM's variables or the user's name drivers or a GPU.
    #[test]
    #[cfg(unix)]
    fn only_an_automatic_vm_with_nothing_named_leaves_nvidias_driver_out() {
        let env = crate::testenv::Env::new("without-nvidia");
        let root = &env.root;
        put_pci(root, "0000:00:02.0", "0x8086", "0x030000", Some("i915"));
        let on = |os, arch| Host { os, arch };
        let linux = on(Os::Linux, Arch::X86_64);
        let none = |_: &str| false;
        let vm = crate::qemu::tests::q35_vm();
        assert!(without_nvidia_in(&vm, linux, none, root));
        for host in [on(Os::Linux, Arch::Aarch64), on(Os::Windows, Arch::X86_64)] {
            assert!(!without_nvidia_in(&vm, host, none, root), "{host:?}");
        }
        for named in [
            "VK_DRIVER_FILES",
            "VK_ICD_FILENAMES",
            "VK_LOADER_DRIVERS_DISABLE",
            "MESA_VK_DEVICE_SELECT",
            "DRI_PRIME",
        ] {
            assert!(
                !without_nvidia_in(&vm, linux, |v| v == named, root),
                "{named}"
            );
            let mut own = vm.clone();
            own.config.extra_env.insert(named.into(), "x".into());
            assert!(!without_nvidia_in(&own, linux, none, root), "{named}");
        }
        let gpus = [
            crate::vm::Gpu {
                select: Some("8086:a7a0".into()),
                ..Default::default()
            },
            crate::vm::Gpu {
                driver_file: Some("/icd/intel.json".into()),
                ..Default::default()
            },
        ];
        for gpu in gpus {
            let mut picked = vm.clone();
            picked.config.gpu = gpu;
            assert!(!without_nvidia_in(&picked, linux, none, root));
        }
    }

    /// The library's list says why no GPU can run a VM, and what a VM runs on instead: the words of
    /// a create for a GPU that lacks something, one or many, for no GPU at all, and for a CPU
    /// implementation beside either. A usable GPU gives none, whatever is beside it; and a list
    /// cut short, one with a line of another form, and an older build's answer give no devices.
    #[test]
    fn a_host_whose_gpus_cannot_run_a_vm_is_told_why() {
        let note = |said: &str| no_gpu_note("mac", &checked_in(said).unwrap(), || None);
        let old = "gpu\tOld card\tVulkan 1.3; it has 1.1.7\n";
        assert_eq!(
            note(&format!("{old}listed\n")).unwrap(),
            "mac won't start on this computer as it is: Old card lacks what VMs need (Vulkan \
             1.3; it has 1.1.7). A newer driver may have it"
        );
        let many = note("gpu\tCard\ta\tb\tc\td\te\nlisted\n").unwrap();
        assert!(
            many.contains("Card lacks what VMs need (a, b, c and 2 more). "),
            "{many}"
        );
        assert_eq!(
            note("listed\n").unwrap(),
            "mac won't start on this computer as it is: no GPU with a Vulkan driver was found. \
             Install your GPU's own driver, or restart if you have just updated it"
        );
        assert_eq!(
            note(&format!("{old}cpu\tllvmpipe\nlisted\n")).unwrap(),
            "mac will be very slow on this computer as it is: no GPU can be used, so the CPU draws \
             its picture (llvmpipe). Old card lacks what VMs need (Vulkan 1.3; it has 1.1.7). A \
             newer driver may have it"
        );
        let alone = note("cpu\tllvmpipe (LLVM 23.1.7, 256 bits)\nlisted\n").unwrap();
        assert!(
            alone.contains("(llvmpipe). No GPU with a Vulkan driver was found. "),
            "{alone}"
        );
        assert_eq!(
            note(&format!("{old}cpu\tllvmpipe\ngpu\tNew\nlisted\n")),
            None
        );
        // One this account may not open is not in the list, and its driver is there.
        let closed = |said: &str| {
            let closed = || Some("you can't open it. Add yourself to its group".to_string());
            no_gpu_note("mac", &checked_in(said).unwrap(), closed).unwrap()
        };
        assert_eq!(
            closed("listed\n"),
            "mac won't start on this computer as it is: you can't open it. Add yourself \
             to its group"
        );
        assert!(
            closed("cpu\tllvmpipe\nlisted\n")
                .ends_with("(llvmpipe). You can't open it. Add yourself to its group")
        );
        for not_whole in ["", old, "gpu\nlisted\n", "gpu\tCard listed\n"] {
            assert_eq!(checked_in(not_whole), None, "{not_whole:?}");
        }
    }

    /// The library's program is asked beside QEMU, by its name and argument; where it is not there,
    /// fails or hangs, nothing is known, and what asked goes on.
    #[cfg(target_os = "linux")]
    #[test]
    fn the_library_s_check_is_asked_beside_qemu_and_may_be_absent() {
        let env = crate::testenv::Env::new("gpu-checked");
        let qemu = env.root.join("qemu-system-x86_64");
        assert_eq!(checked(&qemu), None);
        let answers = |script: &str| {
            crate::testenv::program(&env.root.join(HELPER), script);
            checked(&qemu)
        };
        let lists = "#!/bin/sh\n[ \"$1\" = devices ] && printf 'gpu\\tCard\\nlisted\\n\\n'\n";
        let card = Checked {
            name: "Card".into(),
            cpu: false,
            lacks: Vec::new(),
        };
        assert_eq!(answers(lists), Some(vec![card]));
        assert_eq!(answers("#!/bin/sh\nexit 3\n"), None);
        let from = std::time::Instant::now();
        assert_eq!(answers("#!/bin/sh\nexec sleep 60\n"), None);
        assert!(
            from.elapsed() < CHECK_WAIT * 4,
            "it took {:?}",
            from.elapsed()
        );
    }

    /// A probe's answer is taken as soon as it is written: its process, which then lets go of its
    /// driver, is not waited for. One that ends with no empty line is read to its end, and one
    /// that says nothing in time is killed, and gives none.
    #[cfg(unix)]
    #[test]
    fn a_probes_answer_does_not_wait_for_its_process_to_end() {
        use std::time::{Duration, Instant};
        let said = |script: &str, wait| {
            let child = std::process::Command::new("sh")
                .args(["-c", script])
                .stdout(std::process::Stdio::piped())
                .stderr(std::process::Stdio::null())
                .spawn()
                .unwrap();
            let from = Instant::now();
            (said_by(child, wait), from.elapsed())
        };
        let (answer, took) = said("echo a; echo b; echo; sleep 20", Duration::from_secs(15));
        assert_eq!(answer.as_deref(), Some("a\nb\n"));
        assert!(took < Duration::from_secs(10), "it took {took:?}");
        let (answer, _) = said("echo a", Duration::from_secs(15));
        assert_eq!(answer.as_deref(), Some("a\n"));
        let (answer, took) = said("sleep 20", Duration::from_millis(200));
        assert_eq!(answer, None);
        assert!(took < Duration::from_secs(10), "it took {took:?}");
    }

    /// A VM's GPU named by its manifest alone finds its driver again by its name, device ID and
    /// manifest's file name: where it is, kept; in another directory, as a driver update on
    /// Windows moves it, moved; nowhere, gone. Another GPU of the manifest, or another manifest
    /// for the same GPU, is not it.
    #[test]
    fn a_vm_finds_its_gpus_driver_again() {
        let (old, new) = (
            "/ds/iigd_dch.inf_amd64_0a1b/igvk64.json",
            "/ds/iigd_dch.inf_amd64_9f8e/igvk64.json",
        );
        let uhd = "Intel(R) UHD Graphics 630";
        let vm = crate::vm::Gpu {
            driver_file: Some(old.into()),
            device_id: None,
            select: None,
            pci: None,
            name: Some(uhd.into()),
        };
        let nv = gpu(
            "GTX 1650 Ti",
            (0x10de, 0x1f95),
            "discrete",
            "/nv/nv-vk64.json",
        );
        let at = |file: &str| vec![gpu(uhd, (0x8086, 0x3e9b), "integrated", file)];
        assert_eq!(refind(&vm, &[vec![nv.clone()], at(old)]), Driver::Kept);
        assert_eq!(
            refind(&vm, &[vec![nv.clone()], at(new)]),
            Driver::Moved(new.into())
        );
        assert_eq!(refind(&vm, &[at(new), at(old)]), Driver::Kept);
        assert_eq!(refind(&vm, &[vec![nv.clone()]]), Driver::Gone);
        assert_eq!(refind(&vm, &[]), Driver::Gone);
        // Another manifest's file name, or another device ID, is another driver or GPU.
        assert_eq!(refind(&vm, &[at("/ds/x/igvk32.json")]), Driver::Gone);
        let with_id = crate::vm::Gpu {
            device_id: Some(0x3e92),
            ..vm.clone()
        };
        assert_eq!(refind(&with_id, &[at(new)]), Driver::Gone);
        // Nothing to find it by: as it is.
        let typed = crate::vm::Gpu {
            name: None,
            ..vm.clone()
        };
        assert_eq!(refind(&typed, &[]), Driver::Kept);
    }

    /// A start limits the loader to the manifest that, asked alone, finds the VM's GPU and no
    /// other driver's: the one its settings keep, or one of its file name in another directory
    /// where that one is gone. On hybrid hosts each pick gets its own driver, whichever vendor's,
    /// with the driver's other GPUs. It asks no manifest of another file name, which is another
    /// driver, slow or not.
    #[test]
    fn a_start_loads_the_picked_gpus_driver_alone() {
        let (nv, amd, lvp) = ("/icd/nvidia.json", "/icd/radeon.json", "/icd/lvp.json");
        let files: Vec<PathBuf> = [amd, lvp, nv].map(PathBuf::from).into();
        let host = |file: &Path| -> Vec<GpuInfo> {
            let driver = |n: &str, ids, kind, id| GpuInfo {
                driver_id: id,
                ..gpu(n, ids, kind, file.to_str().unwrap())
            };
            match file.to_str().unwrap() {
                "/icd/nvidia.json" => vec![driver("RTX 3090", (0x10de, 0x2204), "discrete", 4)],
                "/icd/radeon.json" => vec![
                    driver("XTX", (0x1002, 0x744c), "discrete", 3),
                    driver("780M", (0x1002, 0x15bf), "integrated", 3),
                ],
                other => panic!("{other} was asked"),
            }
        };
        let pick = |file: &str, ids: &str| crate::vm::Gpu {
            driver_file: Some(file.into()),
            select: Some(ids.into()),
            ..Default::default()
        };
        for (file, ids) in [(nv, "10de:2204"), (amd, "1002:744c"), (amd, "1002:15bf")] {
            assert_eq!(
                own_driver(&pick(file, ids), &files, &host),
                Some(file.into()),
                "{ids}"
            );
        }
        // The manifest moved: found again by its file name.
        let old = pick("/old/nvidia.json", "10de:2204");
        assert_eq!(own_driver(&old, &files, &host), Some(nv.into()));
    }

    /// A VM's graphics are in the host's RAM where the GPU it runs on is integrated or the CPU: the
    /// one its settings name by its IDs or its manifest, else the first, a discrete one before
    /// others, and a Mac's. A GPU that is not there, and one the VM's own variables name, are not
    /// known to be, and neither that one nor a Mac's has the host's GPUs asked.
    #[test]
    fn a_vms_graphics_are_in_the_hosts_ram_on_a_gpu_that_shares_it() {
        let rtx = || gpu("RTX", (0x10de, 0x2204), "discrete", "/icd/nvidia.json");
        let iris = || gpu("Iris", (0x8086, 0xa7a0), "integrated", "/icd/intel.json");
        let lvp = || gpu("llvmpipe", (0x10005, 0), "cpu", "/icd/lvp.json");
        let linux = Host {
            os: Os::Linux,
            arch: Arch::X86_64,
        };
        let mut vm = crate::qemu::tests::q35_vm();
        let on = |vm: &crate::vm::Vm, gpus: &[GpuInfo]| shares_ram(vm, linux, &|| gpus.to_vec());
        assert!(on(&vm, &[iris(), lvp()]));
        assert!(!on(&vm, &[rtx(), iris(), lvp()]));
        assert!(!on(&vm, &[]));
        for (picked, shares) in [(rtx(), false), (iris(), true), (lvp(), true)] {
            vm.config.gpu = picked.to_config();
            assert_eq!(on(&vm, &[rtx(), iris(), lvp()]), shares, "{}", picked.name);
            let others = [rtx(), iris(), lvp()].into_iter();
            let others: Vec<GpuInfo> = others.filter(|g| g.name != picked.name).collect();
            assert!(!on(&vm, &others), "{} is gone", picked.name);
        }
        vm.config.gpu = Default::default();
        let mut own = vm.clone();
        own.config.extra_env.insert("DRI_PRIME".into(), "1".into());
        let mac = Host {
            os: Os::Mac,
            arch: Arch::Aarch64,
        };
        let unasked = || panic!("the host's GPUs were asked");
        assert!(!shares_ram(&own, linux, &unasked));
        assert!(shares_ram(&vm, mac, &unasked));
    }

    /// The loader stays unlimited, so that the VM starts with every driver as before, wherever its
    /// GPU's driver is not known to be enough: the GPU gone from the driver, or never the
    /// driver's; a loader that goes past the manifest it is given; one of two GPUs of the same IDs
    /// that the driver no longer has at its address; a manifest gone; a GPU named by no IDs; a host
    /// with one manifest.
    #[test]
    fn a_start_loads_every_driver_where_the_gpus_own_is_not_enough() {
        let files: Vec<PathBuf> = ["/icd/a.json", "/icd/b.json"].map(PathBuf::from).into();
        let vm = crate::vm::Gpu {
            driver_file: Some("/icd/a.json".into()),
            select: Some("8086:a7a0".into()),
            ..Default::default()
        };
        let own = || GpuInfo {
            driver_id: 5,
            pci: Some("0000:00:02.0".into()),
            ..gpu("Iris", (0x8086, 0xa7a0), "integrated", "/icd/a.json")
        };
        let other = || gpu("RTX", (0x10de, 0x2204), "discrete", "/icd/a.json");
        assert_eq!(
            own_driver(&vm, &files, &|_| vec![own()]),
            Some("/icd/a.json".into())
        );
        assert_eq!(own_driver(&vm, &files, &|_| Vec::new()), None);
        assert_eq!(own_driver(&vm, &files, &|_| vec![other()]), None);
        assert_eq!(own_driver(&vm, &files, &|_| vec![own(), other()]), None);
        assert_eq!(own_driver(&vm, &files[..1], &|_| vec![own()]), None);
        assert_eq!(own_driver(&vm, &files[1..], &|_| vec![own()]), None);
        let at = |pci: &str| crate::vm::Gpu {
            pci: Some(pci.into()),
            ..vm.clone()
        };
        assert!(own_driver(&at("0000:00:02.0"), &files, &|_| vec![own()]).is_some());
        assert_eq!(
            own_driver(&at("0000:03:00.0"), &files, &|_| vec![own()]),
            None
        );
        let by_file = crate::vm::Gpu {
            select: None,
            ..vm.clone()
        };
        assert_eq!(own_driver(&by_file, &files, &|_| vec![own()]), None);
    }

    /// Where the user's environment names the drivers the loader reads, no other is looked at,
    /// though the host has them installed: files, the manifests of a directory, and, where only the
    /// older variable is set, its own. Finding no GPU then says so, and with neither set, or set
    /// to nothing, says nothing.
    #[test]
    fn only_the_drivers_the_user_names_are_looked_at() {
        let env = crate::testenv::Env::new("named-drivers");
        let dir = env.root.join("icd.d");
        std::fs::create_dir(&dir).unwrap();
        for f in ["b.json", "a.json", "readme"] {
            std::fs::write(dir.join(f), "{}").unwrap();
        }
        let one = env.root.join("one.json");
        for v in DRIVER_FILES {
            env.set(v, "");
        }
        assert_eq!(icd_files(), installed_icd_files());
        assert_eq!(named_note(), None);
        env.set("VK_ICD_FILENAMES", &one);
        assert_eq!(icd_files(), std::slice::from_ref(&one));
        let named = std::env::join_paths([&one, &dir]).unwrap();
        env.set("VK_DRIVER_FILES", &named);
        let both = [one, dir.join("a.json"), dir.join("b.json")];
        assert_eq!(icd_files(), both);
        let said = named_note().unwrap();
        let begins = "VK_DRIVER_FILES is set, so only the Vulkan drivers it names are looked at: ";
        assert!(said.starts_with(begins), "{said}");
        assert!(said.contains(&*named.to_string_lossy()), "{said}");
    }

    /// Drivers a VM's variables or the user's environment name are the ones loaded, and a GPU a
    /// VM's variables pick is found whatever its driver. A pick in the user's environment is not
    /// QEMU's, which gets the VM's.
    #[test]
    fn variables_that_name_drivers_stand() {
        let is = |name: &'static str| move |v: &str| v == name;
        for v in ["VK_DRIVER_FILES", "VK_ICD_FILENAMES", "VK_ADD_DRIVER_FILES"] {
            assert!(
                names_drivers(is(v), is("")) && names_drivers(is(""), is(v)),
                "{v}"
            );
        }
        for v in ["MESA_VK_DEVICE_SELECT", "DRI_PRIME"] {
            assert!(
                names_drivers(is(v), is("")) && !names_drivers(is(""), is(v)),
                "{v}"
            );
        }
        assert!(!names_drivers(is("REIMS_VGPU_LOG"), is("PATH")));
    }

    /// RADV drives two GPUs, and AMDVLK reaches one of them too; NVIDIA's driver and lavapipe
    /// one each.
    #[test]
    fn a_shared_driver_and_shared_ids_are_marked() {
        let mut gpus = vec![
            gpu("RTX 3090", (0x10de, 0x2204), "discrete", "/icd/nvidia.json"),
            gpu(
                "XTX (RADV)",
                (0x1002, 0x744c),
                "discrete",
                "/icd/radeon.json",
            ),
            gpu(
                "780M (RADV)",
                (0x1002, 0x15bf),
                "integrated",
                "/icd/radeon.json",
            ),
            gpu(
                "XTX (AMDVLK)",
                (0x1002, 0x744c),
                "discrete",
                "/icd/amd.json",
            ),
            gpu("llvmpipe", (0x10005, 0), "cpu", "/icd/lvp.json"),
        ];
        mark_shared(&mut gpus);
        let marks: Vec<(bool, bool)> = gpus
            .iter()
            .map(|g| (g.shares_driver, g.shares_ids))
            .collect();
        assert_eq!(
            marks,
            [
                (false, false),
                (true, true),
                (true, false),
                (false, true),
                (false, false)
            ]
        );
    }

    /// A GPU of the list is named by its IDs, its device ID kept where its driver drives several;
    /// a CPU implementation and a GPU whose IDs another manifest reaches too, by their driver's
    /// manifest alone (the module doc).
    #[test]
    fn a_pick_is_named_by_its_ids_where_they_name_it() {
        let mut g = gpu(
            "NVIDIA GeForce RTX 3090",
            (0x10de, 0x2204),
            "discrete",
            "/icd/nvidia.json",
        );
        assert_eq!(
            g.to_config(),
            crate::vm::Gpu {
                driver_file: Some("/icd/nvidia.json".into()),
                device_id: None,
                select: Some("10de:2204".into()),
                pci: None,
                name: Some("NVIDIA GeForce RTX 3090".into()),
            }
        );
        g.shares_driver = true;
        assert_eq!(g.to_config().device_id, Some(0x2204));
        assert_eq!(g.to_config().select.as_deref(), Some("10de:2204"));
        g.shares_ids = true;
        assert_eq!(g.to_config().select, None);
        assert_eq!(
            g.to_config().driver_file.as_deref(),
            Some(std::path::Path::new("/icd/nvidia.json"))
        );
        let lvp = gpu("llvmpipe", (0x10005, 0), "cpu", "/icd/lvp.json");
        assert_eq!(lvp.to_config().select, None);
        let small = gpu("virtio", (0x1af4, 0x50), "virtual", "/icd/virtio.json");
        assert_eq!(small.to_config().select.as_deref(), Some("1af4:0050"));
        assert_eq!(small.to_config().selected().unwrap(), Some((0x1af4, 0x50)));
    }

    /// Two cards of one model, the same IDs, name and manifest at two PCI addresses, are two
    /// GPUs of the list, each picked by its address and labelled with it; a probe that found
    /// them again past its manifest, at their addresses, adds neither again; and where the
    /// driver gives no address, the two are one entry, as before addresses were read. Seen on a
    /// host with two FirePro D700s (1002:6798), which the list gave as one.
    #[test]
    fn two_cards_of_one_model_are_listed_and_picked_by_their_addresses() {
        let d700 = |file: &str, pci: Option<&str>| GpuInfo {
            pci: pci.map(String::from),
            ..gpu(
                "AMD Radeon R9 200 / HD 7900 Series (RADV TAHITI)",
                (0x1002, 0x6798),
                "discrete",
                file,
            )
        };
        let (radv, lvp) = ("/icd/radeon_icd.x86_64.json", "/icd/lvp_icd.x86_64.json");
        let (a, b) = ("0000:02:00.0", "0000:06:00.0");
        let list = from_probes(vec![
            vec![d700(radv, Some(a)), d700(radv, Some(b))],
            vec![
                gpu("llvmpipe", (0x10005, 0), "cpu", lvp),
                d700(lvp, Some(a)),
                d700(lvp, Some(b)),
            ],
        ]);
        assert_eq!(list.len(), 3, "{list:?}");
        assert_eq!(list[2].name, "llvmpipe");
        for g in &list[..2] {
            assert!(g.twin, "{g:?}");
            assert_eq!(g.driver_file.to_str(), Some(radv));
        }
        let (label, want) = (list[1].label(), format!("x86_64.json, at {b})"));
        assert!(label.ends_with(&want), "{label}");
        let pick = list[1].to_config();
        assert_eq!(pick.pci.as_deref(), Some(b));
        assert_eq!(pick.select.as_deref(), Some("1002:6798"));
        let prime = pick.dri_prime().unwrap();
        assert_eq!(prime.as_deref(), Some("pci-0000_06_00_0"));
        assert_eq!(list[0].to_config().pci.as_deref(), Some(a));
        // One card alone keeps no address in its settings: its IDs name it.
        let one = from_probes(vec![vec![d700(radv, Some(a))]]);
        assert!(!one[0].twin);
        assert_eq!(one[0].to_config().pci, None);
        // No address from the driver: the two are one entry, named by their IDs.
        let blind = from_probes(vec![vec![d700(radv, None), d700(radv, None)]]);
        assert_eq!(blind.len(), 1);
        assert_eq!(blind[0].to_config().pci, None);
    }

    /// A probe that found several drivers' GPUs went past its manifest: its GPUs are named by
    /// their IDs, and one a probe of its own manifest found is listed from that probe. Seen on a
    /// Windows host, where the probe of Intel's manifest found the GTX too and saved it under
    /// Intel's manifest.
    #[test]
    fn gpus_a_probe_found_past_its_manifest_are_named_by_their_ids() {
        let found = |name: &str, ids: (u32, u32), kind: &str, file: &str, driver_id: u32| GpuInfo {
            driver_id,
            ..gpu(name, ids, kind, file)
        };
        let (intel, nvidia) = ("/icd/igvk64.json", "/icd/nv-vk64.json");
        let uhd = |file| found("Intel UHD", (0x8086, 0x9bc4), "integrated", file, 5);
        let gtx = |file| found("GTX 1650 Ti", (0x10de, 0x1f95), "discrete", file, 4);
        let picks = |gpus: &[GpuInfo]| {
            gpus.iter()
                .map(|g| {
                    let c = g.to_config();
                    (g.name.clone(), c.select, c.driver_file, g.past_manifest)
                })
                .collect::<Vec<_>>()
        };
        let pick = |name: &str, select: &str, file: &str, past| {
            (
                name.to_owned(),
                Some(select.to_owned()),
                Some(PathBuf::from(file)),
                past,
            )
        };
        // Every probe found both GPUs: each is listed once, by its IDs.
        let every = from_probes(vec![
            vec![uhd(intel), gtx(intel)],
            vec![gtx(nvidia), uhd(nvidia)],
        ]);
        assert_eq!(
            picks(&every),
            [
                pick("GTX 1650 Ti", "10de:1f95", intel, true),
                pick("Intel UHD", "8086:9bc4", intel, true)
            ]
        );
        assert_eq!(every[0].label(), "GTX 1650 Ti (discrete)");
        assert_ne!(
            every[0].to_config(),
            every[1].to_config(),
            "the picks differ"
        );
        // NVIDIA's probe kept to its manifest: the GTX is listed from it.
        let one = from_probes(vec![vec![uhd(intel), gtx(intel)], vec![gtx(nvidia)]]);
        assert_eq!(
            picks(&one),
            [
                pick("GTX 1650 Ti", "10de:1f95", nvidia, false),
                pick("Intel UHD", "8086:9bc4", intel, true)
            ]
        );
        // Each probe kept to its manifest: as before.
        let both = from_probes(vec![vec![uhd(intel)], vec![gtx(nvidia)]]);
        assert_eq!(
            picks(&both),
            [
                pick("GTX 1650 Ti", "10de:1f95", nvidia, false),
                pick("Intel UHD", "8086:9bc4", intel, false)
            ]
        );
        assert_eq!(both[0].label(), "GTX 1650 Ti (discrete, nv-vk64.json)");
        // Drivers that do not say their ID are told apart by vendor; two manifests of one name
        // (a 32-bit and a 64-bit one) list a GPU once.
        let unsaid = from_probes(vec![
            vec![found("A", (0x1002, 1), "discrete", "/a/x.json", 0)],
            vec![found("A", (0x1002, 1), "discrete", "/b/x.json", 0)],
            vec![
                found("B", (0x10de, 2), "discrete", "/c/y.json", 0),
                found("C", (0x8086, 3), "integrated", "/c/y.json", 0),
            ],
        ]);
        assert_eq!(
            picks(&unsaid),
            [
                pick("A", "1002:0001", "/a/x.json", false),
                pick("B", "10de:0002", "/c/y.json", true),
                pick("C", "8086:0003", "/c/y.json", true)
            ]
        );
    }
}
