//! The host reims-ctl runs on, and the machine profiles it can run there.
//!
//! A profile is one QEMU machine for one guest architecture: its binary, accelerator, devices
//! and what it can attach. Each host supports the profiles [`Profile::supported_on`] lists:
//! - Linux and Windows on x86-64: [`Profile::Q35X86_64`], `q35` booted through OpenCore, with
//!   reims-vgpu's own GPU device, on KVM on Linux and on the Windows Hypervisor Platform (WHPX)
//!   on Windows;
//! - an arm64 Mac, arm64 Linux, and Linux and Windows on x86-64: [`Profile::VmappleArm64`],
//!   QEMU's `vmapple` booted by Ambrosia (ambrosia.rs), with reims-vgpu's own GPU device, whose
//!   VMs reims-ctl makes by restoring macOS from an IPSW (restore.rs): on Hypervisor.framework
//!   (HVF) on a Mac, on KVM on arm64 Linux, on Rootstock on x86-64 where QEMU has it and it can run
//!   it ([`crate::engine`]), and elsewhere on x86-64 emulated by QEMU's TCG, where an arm64 guest runs
//!   several times slower than on an arm64 host. On x86-64 it is the second profile,
//!   an IPSW's, and q35 the default. Of Windows we have only a contributor's report (PR 203):
//!   macOS 27.2.1 booted to its desktop on Windows 11, on an Intel Core i7-12700H with an RTX
//!   3060 Laptop GPU; the lab has run none there (docs/qemu.md, "arm64 guests").
//!
//! Any other host runs none ([`UNSUPPORTED`]).
//!
//! Another host or guest architecture is another profile (x86-64 guests on an Intel Mac would be
//! `q35` on HVF, without the memfd RAM only Linux has): add it here and in `qemu.rs`.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fmt;

/// What reims-ctl tells a host it runs no VMs on, for a create or a start there.
pub const UNSUPPORTED: &str = "reims-ctl runs x86-64 VMs on Linux and Windows x86-64 hosts, \
                               and arm64 VMs on arm64 Macs, arm64 Linux, and x86-64 Linux and Windows";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Os {
    Mac,
    Linux,
    Windows,
    Other,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Arch {
    Aarch64,
    X86_64,
    Other,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Host {
    pub os: Os,
    pub arch: Arch,
}

impl Host {
    pub fn current() -> Host {
        let os = if cfg!(target_os = "macos") {
            Os::Mac
        } else if cfg!(target_os = "linux") {
            Os::Linux
        } else if cfg!(windows) {
            Os::Windows
        } else {
            Os::Other
        };
        let arch = if cfg!(target_arch = "aarch64") {
            Arch::Aarch64
        } else if cfg!(target_arch = "x86_64") {
            Arch::X86_64
        } else {
            Arch::Other
        };
        Host { os, arch }
    }

    pub fn default_profile(self) -> Option<Profile> {
        Profile::supported_on(self).first().copied()
    }
}

/// Whether KVM here offers VMX to its guests: `kvm_intel` is loaded, which only a CPU with VMX
/// allows, and its `nested` is on, Linux's default since 4.20. AMD's KVM offers SVM instead,
/// which macOS's Hypervisor.framework does not drive, and HVF offers neither.
pub fn kvm_nested_vmx() -> bool {
    std::fs::read_to_string("/sys/module/kvm_intel/parameters/nested")
        .is_ok_and(|s| matches!(s.trim(), "Y" | "1"))
}

/// Where this CPU's standard XSAVE layout puts the AVX-512 state components 5, 6 and 7 (the
/// opmask, ZMM_Hi256 and Hi16_ZMM), as CPUID leaf 0xD's sub-leaves report them, where the host's OS
/// keeps them (XCR0 bits 5-7, which KVM and WHPX offer their guests where they are set); None where
/// it does not, and on a host other than x86-64 Linux or Windows. Intel's CPUs put them at 1088,
/// 1152 and 1664, AMD's Zen 4 at 832, 896 and 1408.
#[cfg(all(
    any(target_os = "linux", target_os = "windows"),
    target_arch = "x86_64"
))]
pub fn avx512_xstate_offsets() -> Option<[u32; 3]> {
    use std::arch::x86_64::{__cpuid_count, _xgetbv};
    // CPUID.1:ECX.OSXSAVE: the OS turned XSAVE on, so XGETBV reads XCR0.
    if __cpuid_count(1, 0).ecx & (1 << 27) == 0 {
        return None;
    }
    // SAFETY: OSXSAVE is set, so the CPU has XGETBV and XCR0 is readable.
    let xcr0 = unsafe { _xgetbv(0) };
    (xcr0 & 0xe0 == 0xe0).then(|| [5, 6, 7].map(|c| __cpuid_count(0xd, c).ebx))
}

/// Where this CPU's standard XSAVE layout puts the AVX-512 state components; None on a host other
/// than x86-64 Linux or Windows.
#[cfg(not(all(
    any(target_os = "linux", target_os = "windows"),
    target_arch = "x86_64"
)))]
pub fn avx512_xstate_offsets() -> Option<[u32; 3]> {
    None
}

/// The first macOS whose x86-64 guests need AVX2 of the host's CPU, which a KVM or WHPX guest's
/// CPU has only where the host's has: QEMU drops a feature the host lacks from any CPU model.
/// **Measured** 2026-12-03 under KVM on a Core i9-13900H, with AVX2 hidden from the guest
/// (potluck jobs 86342 and 86386): macOS 13.7.8, 14.8.9, 15.8.2 and 26.7.2 on
/// reims-ctl's Skylake-Client-noTSX-IBRS line with `-avx2`, and 26.7.2 also on that line with
/// what an Ivy Bridge lacks hidden too (FMA, BMI1, BMI2, MOVBE, LZCNT, RDSEED, ADX, SMAP,
/// INVPCID, XSAVEC and PCID) and on IvyBridge-IBRS. In every boot the kernel starts and mounts
/// the system, then launchd cannot load `/usr/lib/libSystem.B.dylib` ("no dyld cache": the
/// system's shared cache is built for CPUs with AVX2 alone), the kernel panics ("initproc failed
/// to start") and the VM restarts, over and over. A user's report of macOS 26.7.3 on a Xeon E5
/// v2 (Ivy Bridge-EP, no AVX2) stopping at OpenCore's handoff did not reproduce. No macOS before
/// 13 was booted without AVX2 here, so none is refused: the bound moves only on evidence. A
/// create refuses such a VM, and doctor names the CPU; a start refuses nothing, since a user's
/// own CPU arguments and kexts run such a macOS on such a CPU, so a VM of it made elsewhere
/// still restarts at its first process with no word of ours.
pub const AVX2_FROM_MACOS: u32 = 13;

/// Whether the host's CPU runs AVX2 code, as CPUID and the OS's saved state say
/// (`is_x86_feature_detected!`); None on a host other than x86-64, whose x86-64 VMs reims-ctl
/// does not make.
pub fn has_avx2() -> Option<bool> {
    #[cfg(test)]
    if let Some(avx2) = tests::AVX2.with(|a| *a.borrow()) {
        return avx2;
    }
    cpu_has_avx2()
}

#[cfg(target_arch = "x86_64")]
fn cpu_has_avx2() -> Option<bool> {
    Some(std::arch::is_x86_feature_detected!("avx2"))
}

#[cfg(not(target_arch = "x86_64"))]
fn cpu_has_avx2() -> Option<bool> {
    None
}

/// The CPU model an x86-64 guest's `-cpu` names in place of reims-ctl's own
/// (`vm::default_cpu_model`, Skylake-Client-noTSX-IBRS) on a host whose CPU lacks AVX2
/// ([`model_without_avx2`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HostModel {
    /// QEMU's model: the newest of [`model_without_avx2`]'s whose features the host's CPU has.
    pub name: &'static str,
    /// `+feature`, by QEMU's name, for each feature of reims-ctl's own model that `name` lacks
    /// and the host's CPU has, in [`model_without_avx2`]'s order.
    pub flags: Vec<String>,
    /// The `+feature`s of reims-ctl's own flags (`vm::default_cpu_flags`) whose feature the
    /// host's CPU lacks: the line leaves them out of the VM's flags.
    pub drop: Vec<String>,
}

/// What an x86-64 guest's CPU line names on a host whose CPU has the features `has` answers yes for
/// (QEMU's names), where reims-ctl's own model, Skylake-Client-noTSX-IBRS, would name a CPU the
/// host is not: None where the host has AVX2, and the VM's model stays. Otherwise a line that names
/// no model the host's CPU is not and no feature it lacks: the newest of IvyBridge, SandyBridge,
/// Westmere and Nehalem whose features the host has (`-IBRS`, its IBRS variant, where the host has
/// IBRS), then `+` each feature of Skylake-Client-noTSX-IBRS that the model lacks and the host has,
/// and reims-ctl's own flags without those whose feature the host lacks ([`HostModel::drop`]). The
/// guest's feature bits are then what Skylake-Client-noTSX-IBRS gave it on that host, where QEMU
/// dropped what the host lacks with `check`'s warning, but for KVM's own x2APIC, TSC deadline timer
/// and ARAT on a CPU whose CPUID lacks them. Nehalem is the floor: an older CPU gets its name. An
/// AMD CPU gets the Intel model whose features it has, since no Mac has an AMD CPU. The guest's
/// family and model are OpenCore's leaf 1 spoof in an image reims-util makes (docs/qemu.md, "x86-64
/// macOS guests: the CPU model"); macOS 13 and later on such a host still stop at their first
/// process ([`AVX2_FROM_MACOS`]).
pub fn model_without_avx2(has: &dyn Fn(&str) -> bool) -> Option<HostModel> {
    if has("avx2") {
        return None;
    }
    // Newest first: each model, its IBRS variant, and the features it has beyond the next; a
    // host has a model where it has those of the model and of every one after it.
    const MODELS: [(&str, &str, &[&str]); 4] = [
        (
            "IvyBridge",
            "IvyBridge-IBRS",
            &["f16c", "rdrand", "fsgsbase", "smep", "erms"],
        ),
        (
            "SandyBridge",
            "SandyBridge-IBRS",
            &[
                "avx",
                "xsave",
                "xsaveopt",
                "rdtscp",
                "x2apic",
                "tsc-deadline",
            ],
        ),
        ("Westmere", "Westmere-IBRS", &["aes", "pclmulqdq", "arat"]),
        ("Nehalem", "Nehalem-IBRS", &[]),
    ];
    // Skylake-Client-noTSX-IBRS's features beyond IvyBridge's, but for AVX2, which the host
    // lacks, and TSX, which the model leaves out.
    const SKYLAKES: [&str; 13] = [
        "pcid",
        "fma",
        "movbe",
        "bmi1",
        "bmi2",
        "abm",
        "3dnowprefetch",
        "invpcid",
        "rdseed",
        "adx",
        "smap",
        "xsavec",
        "xgetbv1",
    ];
    let i = (0..MODELS.len()).find(|&i| {
        MODELS[i..]
            .iter()
            .all(|(_, _, needs)| needs.iter().all(|f| has(f)))
    })?;
    let (plain, ibrs, _) = MODELS[i];
    let lacks = SKYLAKES
        .iter()
        .chain(MODELS[..i].iter().flat_map(|(_, _, needs)| needs.iter()));
    let flags = lacks.filter(|f| has(f)).map(|f| format!("+{f}")).collect();
    let drop = crate::vm::default_cpu_flags()
        .split(',')
        .filter(|f| f.strip_prefix('+').is_some_and(|f| !has(f)))
        .map(String::from)
        .collect();
    Some(HostModel {
        name: if has("spec-ctrl") { ibrs } else { plain },
        flags,
        drop,
    })
}

/// [`model_without_avx2`] of this host's CPU, by [`has_avx2`] and CPUID: None on a CPU with
/// AVX2, and on a host other than x86-64.
pub fn host_model_without_avx2() -> Option<HostModel> {
    if has_avx2() != Some(false) {
        return None;
    }
    model_without_avx2(&|f| f != "avx2" && cpuid_has(f))
}

/// The cryptographic features [`crate::vm::default_cpu_model`] leaves out, of those `has`
/// reports, in a fixed order. None adds XSAVE state: SHA-NI works on the XMM registers, and the
/// VEX forms of VAES and VPCLMULQDQ on YMM, which AVX's state holds. VAES and VPCLMULQDQ are the
/// wide forms of AES-NI's and PCLMULQDQ's instructions, so each is taken only with its base
/// instruction and AVX: the model asks those of every host, and `check` takes from the guest
/// whichever the host lacks, so a guest never sees VAES or VPCLMULQDQ without them.
pub fn crypto_features(has: &dyn Fn(&str) -> bool) -> Vec<&'static str> {
    let mut out = Vec::new();
    if has("sha-ni") {
        out.push("sha-ni");
    }
    if has("vaes") && has("aes") && has("avx") {
        out.push("vaes");
    }
    if has("vpclmulqdq") && has("pclmulqdq") && has("avx") {
        out.push("vpclmulqdq");
    }
    out
}

/// [`crypto_features`] of this host's CPU, by CPUID; empty on hosts other than x86-64 or
/// without those extensions.
pub fn host_crypto_features() -> Vec<&'static str> {
    crypto_features(&cpuid_has)
}

/// Whether this host gives VMs its CPU's AES instructions (AES-NI), by the CPU flags its OS
/// reports: on Linux the `aes` flag of /proc/cpuinfo, from which KVM gives a guest its CPUID
/// ([`aes_in_cpuinfo`]); on Windows CPUID's own (leaf 1, ECX bit 25). None where the flags can't
/// be read. Never told from the CPU's model or vendor. None too on a host that is not x86-64, as
/// Macs and arm64 Linux hosts are: there it doesn't apply, so nothing is said of it.
pub fn host_aes() -> Option<bool> {
    if !cfg!(target_arch = "x86_64") {
        return None;
    }
    if cfg!(target_os = "linux") {
        let cpuinfo = std::fs::read_to_string("/proc/cpuinfo").ok();
        return aes_in_cpuinfo(cpuinfo.as_deref());
    }
    cfg!(windows).then(|| cpuid_has("aes"))
}

/// Whether Linux's /proc/cpuinfo, `cpuinfo`, gives the CPU the `aes` flag: whether its first
/// `flags` line lists it. None where there is no cpuinfo, or no `flags` line in it.
fn aes_in_cpuinfo(cpuinfo: Option<&str>) -> Option<bool> {
    let line = cpuinfo?.lines().find(|l| l.starts_with("flags"))?;
    let (_, flags) = line.split_once(':')?;
    Some(flags.split_whitespace().any(|f| f == "aes"))
}

/// Whether CPUID gives this host's CPU `feature`, by QEMU's name: one of those
/// [`model_without_avx2`] or [`host_crypto_features`] asks of a host; false for another.
#[cfg(target_arch = "x86_64")]
fn cpuid_has(feature: &str) -> bool {
    use std::arch::x86_64::{__cpuid, __cpuid_count};
    // The leaf, its subleaf, the register (EAX 0, EBX 1, ECX 2, EDX 3) and the bit.
    let (leaf, sub, reg, bit): (u32, u32, usize, u32) = match feature {
        "pclmulqdq" => (1, 0, 2, 1),
        "ssse3" => (1, 0, 2, 9),
        "fma" => (1, 0, 2, 12),
        "pcid" => (1, 0, 2, 17),
        "sse4.2" => (1, 0, 2, 20),
        "x2apic" => (1, 0, 2, 21),
        "movbe" => (1, 0, 2, 22),
        "popcnt" => (1, 0, 2, 23),
        "tsc-deadline" => (1, 0, 2, 24),
        "aes" => (1, 0, 2, 25),
        "xsave" => (1, 0, 2, 26),
        "avx" => (1, 0, 2, 28),
        "f16c" => (1, 0, 2, 29),
        "rdrand" => (1, 0, 2, 30),
        "fsgsbase" => (7, 0, 1, 0),
        "bmi1" => (7, 0, 1, 3),
        "smep" => (7, 0, 1, 7),
        "bmi2" => (7, 0, 1, 8),
        "erms" => (7, 0, 1, 9),
        "invpcid" => (7, 0, 1, 10),
        "rdseed" => (7, 0, 1, 18),
        "adx" => (7, 0, 1, 19),
        "smap" => (7, 0, 1, 20),
        "sha-ni" => (7, 0, 1, 29),
        "vaes" => (7, 0, 2, 9),
        "vpclmulqdq" => (7, 0, 2, 10),
        "spec-ctrl" => (7, 0, 3, 26),
        "arat" => (6, 0, 0, 2),
        "xsaveopt" => (0xd, 1, 0, 0),
        "xsavec" => (0xd, 1, 0, 1),
        "xgetbv1" => (0xd, 1, 0, 2),
        "abm" => (0x8000_0001, 0, 2, 5),
        "3dnowprefetch" => (0x8000_0001, 0, 2, 8),
        "rdtscp" => (0x8000_0001, 0, 3, 27),
        _ => return false,
    };
    if __cpuid(leaf & 0x8000_0000).eax < leaf {
        return false;
    }
    let r = __cpuid_count(leaf, sub);
    ([r.eax, r.ebx, r.ecx, r.edx][reg] >> bit) & 1 == 1
}

#[cfg(not(target_arch = "x86_64"))]
fn cpuid_has(_feature: &str) -> bool {
    false
}

/// Why an x86-64 VM of macOS `major` does not run on this host, where that macOS needs AVX2
/// ([`AVX2_FROM_MACOS`]) and the host's CPU has none; None where it runs.
pub fn without_avx2(major: u32) -> Option<String> {
    if major < AVX2_FROM_MACOS {
        return None;
    }
    no_avx2(&format!("x86-64 macOS {major} needs"))
}

/// Why no x86-64 macOS from [`AVX2_FROM_MACOS`] on runs on this host, whose CPU has no AVX2:
/// doctor's cpu line. None where they run.
pub fn without_avx2_from() -> Option<String> {
    no_avx2(&format!("x86-64 macOS {AVX2_FROM_MACOS} and later need"))
}

/// The reason [`without_avx2`] and [`without_avx2_from`] give, after `needs` ("x86-64 macOS 13
/// needs"), where the host's CPU has no AVX2.
fn no_avx2(needs: &str) -> Option<String> {
    if has_avx2() != Some(false) {
        return None;
    }
    let cpu = cpu_brand().map(|b| format!(", {b},")).unwrap_or_default();
    Some(format!(
        "{needs} a CPU with AVX2, and this host's CPU{cpu} has none: the system libraries are \
         built for CPUs with AVX2 alone, so the first process cannot start, and the VM restarts \
         over and over"
    ))
}

/// Whether this host's CPU can run arm64 macOS under KVM, which runs a guest on the CPU itself:
/// whether it has pointer authentication (FEAT_PAuth, Armv8.3), which macOS's arm64e code signs and
/// checks its pointers with, and the atomic instructions of Armv8.1 (FEAT_LSE). Both are read from
/// what Linux's /proc/cpuinfo gives the CPU, never told from its model, so a kernel built without
/// pointer authentication, whose KVM gives a guest none either, is one that can't. None on a host
/// that runs arm64 VMs under anything but KVM: HVF's CPUs all have them, and TCG, which emulates
/// the CPU, asks nothing of the host's. None too where the features can't be read.
fn cpu_runs_arm64(host: Host) -> Option<bool> {
    if Profile::VmappleArm64.accel(host) != "kvm" {
        return None;
    }
    // The tests see a CPU's features only where they give them.
    #[cfg(test)]
    let cpuinfo = tests::CPUINFO.with(|c| c.borrow().clone());
    #[cfg(not(test))]
    let cpuinfo = std::fs::read_to_string("/proc/cpuinfo").ok();
    arm64_in_cpuinfo(&cpuinfo?)
}

/// Whether an arm64 Linux's /proc/cpuinfo, `cpuinfo`, gives the CPU what [`cpu_runs_arm64`] asks:
/// `paca` and `pacg`, pointer authentication's two halves, which KVM gives a guest only together,
/// and `atomics`, all on its first `Features` line (Linux writes each CPU the same). None where it
/// has no such line.
fn arm64_in_cpuinfo(cpuinfo: &str) -> Option<bool> {
    let line = cpuinfo.lines().find(|l| l.starts_with("Features"))?;
    let (_, features) = line.split_once(':')?;
    let has = |f: &str| features.split_whitespace().any(|x| x == f);
    Some(["paca", "pacg", "atomics"].into_iter().all(has))
}

/// doctor's cpu line on an arm64 Linux host: whether its CPU runs arm64 macOS
/// ([`cpu_runs_arm64`]), and what is said of it. None where there is nothing to say.
pub fn arm64_cpu_line(host: Host) -> Option<(bool, String)> {
    cpu_runs_arm64(host).map(|runs| {
        let fine = || "pointer authentication and LSE atomics".into();
        (runs, arm64_cpu_problem(host).unwrap_or_else(fine))
    })
}

/// Why no arm64 VM runs on this host, where that is its CPU's doing ([`cpu_runs_arm64`]), and
/// where one would.
pub fn arm64_cpu_problem(host: Host) -> Option<String> {
    (cpu_runs_arm64(host) == Some(false)).then(|| {
        "arm64 macOS needs a CPU with pointer authentication (Armv8.3) and LSE atomics, and Linux \
         doesn't list both for this one. KVM runs macOS on the CPU itself, so an arm64 VM can't \
         start on this computer. It can on an Apple silicon Mac, on an arm64 Linux computer whose \
         /proc/cpuinfo lists paca, pacg and atomics, and on an x86-64 one, which translates \
         macOS's code and is slower"
            .into()
    })
}

/// The maker of the host's CPU, as CPUID's leaf 0 names it: "GenuineIntel", "AuthenticAMD"; empty on
/// a host other than x86-64. A test's CPU is Intel's, whatever runs it, but in `with_cpu_vendor`.
pub fn cpu_vendor() -> String {
    #[cfg(test)]
    {
        tests::VENDOR.with(|v| v.get().to_string())
    }
    #[cfg(all(not(test), target_arch = "x86_64"))]
    {
        let r = std::arch::x86_64::__cpuid(0);
        let name = [r.ebx, r.edx, r.ecx].map(u32::to_le_bytes).concat();
        String::from_utf8_lossy(&name).into_owned()
    }
    #[cfg(all(not(test), not(target_arch = "x86_64")))]
    String::new()
}

/// The host CPU's brand string, as CPUID's leaves 0x80000002 to 0x80000004 give it, up to its first
/// NUL and without the spaces around it: "13th Gen Intel(R) Core(TM) i9-13900H", "AMD Ryzen 7 7840HS w/
/// Radeon 780M Graphics". None on a host other than x86-64, or a CPU without the leaves.
pub fn cpu_brand() -> Option<String> {
    #[cfg(test)]
    if let Some(brand) = tests::BRAND.with(|b| b.borrow().clone()) {
        return brand;
    }
    cpuid_brand()
}

#[cfg(target_arch = "x86_64")]
fn cpuid_brand() -> Option<String> {
    use std::arch::x86_64::__cpuid;
    if __cpuid(0x8000_0000).eax < 0x8000_0004 {
        return None;
    }
    let bytes: Vec<u8> = (0x8000_0002..=0x8000_0004)
        .flat_map(|leaf| {
            let r = __cpuid(leaf);
            [r.eax, r.ebx, r.ecx, r.edx]
                .into_iter()
                .flat_map(u32::to_le_bytes)
        })
        .collect();
    brand_in(&bytes)
}

/// The name in the bytes of CPUID's brand string, which ends at the first NUL, as Linux reads it:
/// firmware that writes a shorter name over a longer one can leave the end of that behind it. Spaces
/// and NULs before the name are padding.
#[cfg(any(target_arch = "x86_64", test))]
fn brand_in(bytes: &[u8]) -> Option<String> {
    let text = String::from_utf8_lossy(bytes);
    let name = text.trim_start_matches(|c: char| c == '\0' || c.is_whitespace());
    let name = name.split('\0').next()?.trim_end();
    (!name.is_empty()).then(|| name.to_string())
}

#[cfg(not(target_arch = "x86_64"))]
fn cpuid_brand() -> Option<String> {
    None
}

/// Whether a window can open for a QEMU run with `env` over this process's environment: it names
/// a Wayland compositor or an X server. Without one, QEMU's GTK window ends QEMU as it starts,
/// where the library's runs headless.
#[cfg(all(unix, not(target_os = "macos")))]
pub fn has_screen(env: &BTreeMap<String, String>) -> bool {
    ["WAYLAND_DISPLAY", "DISPLAY"]
        .iter()
        .any(|v| match env.get(*v) {
            Some(s) => !s.is_empty(),
            None => std::env::var_os(v).is_some_and(|s| !s.is_empty()),
        })
}

/// Whether a window can open for a QEMU run: on a Mac, this process's security session reaches
/// the window server, as a signed-in user's does and an SSH login's does not
/// ([`crate::os::session_has_graphics`]). A VM's variables name no screen there: AppKit reads
/// neither X's nor Wayland's.
#[cfg(target_os = "macos")]
pub fn has_screen(_env: &BTreeMap<String, String>) -> bool {
    crate::os::session_has_graphics()
}

/// Whether a window can open for a QEMU run: on Windows, this process's window station is the
/// one a signed-in user's desktop shows, as it is not for a service's or an SSH login's.
#[cfg(windows)]
pub fn has_screen(_env: &BTreeMap<String, String>) -> bool {
    crate::os::desktop_shown()
}

impl fmt::Display for Os {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Os::Mac => "macOS",
            Os::Linux => "Linux",
            Os::Windows => "Windows",
            Os::Other => std::env::consts::OS,
        })
    }
}

impl fmt::Display for Host {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let arch = match self.arch {
            Arch::Aarch64 => "arm64",
            Arch::X86_64 => "x86-64",
            Arch::Other => std::env::consts::ARCH,
        };
        write!(f, "{} on {arch}", self.os)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Profile {
    #[serde(rename = "q35-x86_64")]
    Q35X86_64,
    /// An arm64 macOS guest on QEMU's `vmapple`, the id the arm64 VMs of an earlier reims-ctl
    /// and the guests Ambrosia's boot check reads have in their settings.
    #[serde(rename = "vmapple-arm64")]
    VmappleArm64,
}

/// The most vCPUs an arm64 VM is given, and starts with: the most that one of ours has been seen to
/// boot with. QEMU's board numbers more of them as Apple's device tree does and tells Rootstock's
/// monitor so, and by the notes of the release that is pinned ([`crate::rootstock`]) macOS 27.3 comes
/// up there with 18, 20 and 24. An arm64 VM of ours seen to boot with more raises this number alone, up
/// to the board's own most, 32.
pub const ARM64_CPUS_MAX: u32 = 16;

/// Where an arm64 VM's memory begins, in MiB of its addresses: QEMU's vmapple board has the devices below.
const ARM64_MEMORY_AT_MIB: u64 = 4 << 10;

/// The most memory, in MiB, that an arm64 VM starts with on Rootstock ([`crate::engine::check_memory`]).
/// Rootstock refuses a machine whose memory ends above 192 GiB of its addresses. Measured: a guest
/// starts with 188 GiB, and with 189 and more the monitor ends the start.
pub const ROOTSTOCK_MEMORY_MAX_MIB: u64 = (192 << 10) - ARM64_MEMORY_AT_MIB;

/// The rate of the counter macOS runs with on every Mac, in Hz.
pub const MACS_COUNTER_HZ: u64 = 24_000_000;

/// The rate of this host's counter in Hz, which KVM gives an arm64 guest as it is: None but on an
/// arm64 Linux host.
pub fn counter_hz() -> Option<u64> {
    #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
    {
        let hz: u64;
        // SAFETY: Linux lets a program read CNTFRQ_EL0, as it does the counter itself.
        unsafe {
            std::arch::asm!("mrs {}, cntfrq_el0", out(reg) hz, options(nomem, nostack, preserves_flags));
        }
        Some(hz)
    }
    #[cfg(not(all(target_os = "linux", target_arch = "aarch64")))]
    None
}

/// Whether an arm64 guest on `accel` gets a counter faster than a Mac's, on a host whose own runs at
/// `counter_hz` ([`counter_hz`]): KVM alone gives a guest the host's. Ambrosia then has macOS's
/// kernel scale it down to 24 MHz.
pub fn fast_counter(accel: &str, counter_hz: Option<u64>) -> bool {
    accel == "kvm" && counter_hz.is_some_and(|hz| hz > MACS_COUNTER_HZ)
}

impl Profile {
    /// The most vCPUs a VM can have.
    pub fn cpus_max(self) -> u32 {
        match self {
            Profile::Q35X86_64 => 256,
            Profile::VmappleArm64 => ARM64_CPUS_MAX,
        }
    }

    pub fn supported_on(host: Host) -> &'static [Profile] {
        match (host.os, host.arch) {
            (Os::Linux | Os::Windows, Arch::X86_64) => &[Profile::Q35X86_64, Profile::VmappleArm64],
            (Os::Mac | Os::Linux, Arch::Aarch64) => &[Profile::VmappleArm64],
            _ => &[],
        }
    }

    pub fn id(self) -> &'static str {
        match self {
            Profile::Q35X86_64 => "q35-x86_64",
            Profile::VmappleArm64 => "vmapple-arm64",
        }
    }

    /// What it is, with its accelerator on `host`.
    pub fn describe(self, host: Host) -> &'static str {
        match (self, self.accel(host)) {
            (Profile::Q35X86_64, "whpx") => "x86-64 macOS guest (q35 and OpenCore, WHPX)",
            (Profile::Q35X86_64, _) => "x86-64 macOS guest (q35 and OpenCore, KVM)",
            (Profile::VmappleArm64, "hvf") => "arm64 macOS guest (vmapple and Ambrosia, HVF)",
            (Profile::VmappleArm64, "kvm") => "arm64 macOS guest (vmapple and Ambrosia, KVM)",
            (Profile::VmappleArm64, _) => {
                "arm64 macOS guest (vmapple and Ambrosia, emulated by TCG)"
            }
        }
    }

    /// [`Profile::describe`], where the accelerator `engine` of QEMU's own runs the VM, if one does
    /// ([`crate::engine`]).
    pub fn describe_on(self, host: Host, engine: Option<&str>) -> String {
        match engine {
            Some(name) => format!(
                "arm64 macOS guest (vmapple and Ambrosia, {})",
                crate::engine::called(name)
            ),
            None => self.describe(host).into(),
        }
    }

    /// The QEMU binary's name in the install's `bin`: with `.exe` on Windows.
    pub fn qemu_binary(self) -> &'static str {
        match self {
            Profile::Q35X86_64 if cfg!(windows) => "qemu-system-x86_64.exe",
            Profile::Q35X86_64 => "qemu-system-x86_64",
            Profile::VmappleArm64 if cfg!(windows) => "qemu-system-aarch64.exe",
            Profile::VmappleArm64 => "qemu-system-aarch64",
        }
    }

    /// The accelerator on `host`: for an x86-64 guest KVM, and on Windows the Windows Hypervisor
    /// Platform; for an arm64 guest Hypervisor.framework on a Mac, KVM on arm64 Linux, and TCG,
    /// QEMU's emulation, on an x86-64 host. What follows from TCG, and what can run in its place, is
    /// decided in [`crate::engine`] alone.
    pub fn accel(self, host: Host) -> &'static str {
        match (self, host.os, host.arch) {
            (Profile::Q35X86_64, Os::Windows, _) => "whpx",
            (Profile::Q35X86_64, ..) => "kvm",
            (Profile::VmappleArm64, Os::Mac, _) => "hvf",
            (Profile::VmappleArm64, _, Arch::Aarch64) => "kvm",
            (Profile::VmappleArm64, ..) => "tcg",
        }
    }

    /// Why no VM of it starts on `host`, where that is the Windows Hypervisor Platform's doing
    /// ([`whpx_problem`]), which `whpx` asks (`crate::os::whpx_present`).
    pub fn whpx_problem(self, host: Host, whpx: impl Fn() -> Option<bool>) -> Option<&'static str> {
        (self.accel(host) == "whpx")
            .then(whpx)
            .and_then(whpx_problem)
    }

    /// Why no VM of it starts on `host`, where that is KVM's doing: /dev/kvm doesn't open
    /// ([`open_kvm`]), and what mends that ([`kvm_fix`]).
    pub fn kvm_problem(self, host: Host) -> Option<String> {
        if host.os != Os::Linux || self.accel(host) != "kvm" {
            return None;
        }
        let e = open_kvm().err()?;
        let fix = kvm_fix(host, &e);
        Some(format!("/dev/kvm cannot be opened ({e}): {fix}"))
    }

    /// Whether the guest's RAM must be a shared memfd: the library on Linux builds its views of
    /// guest pages from the file behind the RAM, and refuses RAM without one.
    pub fn memfd_ram(self, host: Host) -> bool {
        host.os == Os::Linux
    }

    /// Whether the guest's RAM must be shared memory of QEMU's RAM backend (`share=on`), which
    /// reims-vgpu's QEMU makes a pagefile-backed section on Windows: the library maps its views
    /// of guest pages from that section, as it does from the memfd on Linux.
    pub fn section_ram(self, host: Host) -> bool {
        host.os == Os::Windows
    }

    /// Whether QEMU takes all of the guest's RAM from the host as it starts, so a host short of
    /// memory ends a start: either machine's memfd is allocated whole on Linux (`prealloc`,
    /// [`crate::qemu`]'s module doc), and its section committed whole on Windows. On a Mac the RAM
    /// is allocated as the guest touches it.
    pub fn ram_whole_at_start(self, host: Host) -> bool {
        self.section_ram(host) || self.memfd_ram(host)
    }

    /// Whether a Vulkan GPU can be chosen: the library runs on the host's Vulkan GPUs on Linux
    /// and Windows, and on a Mac on Mesa's KosmicKrisp, over the Mac's one GPU.
    pub fn gpu_choice(self, host: Host) -> bool {
        matches!(host.os, Os::Linux | Os::Windows)
    }
}

/// Opens /dev/kvm as QEMU does, to read and write.
#[cfg(not(test))]
pub fn open_kvm() -> std::io::Result<()> {
    let mut how = std::fs::OpenOptions::new();
    how.read(true).write(true).open("/dev/kvm").map(drop)
}

/// The tests' [`open_kvm`], which fails only where they say so ([`tests::with_no_kvm`]).
#[cfg(test)]
pub fn open_kvm() -> std::io::Result<()> {
    match tests::KVM.with(|k| k.get()) {
        Some(why) => Err(why.into()),
        None => Ok(()),
    }
}

/// What mends an open of /dev/kvm on `host` that failed with `e`.
pub fn kvm_fix(host: Host, e: &std::io::Error) -> &'static str {
    match e.kind() {
        std::io::ErrorKind::PermissionDenied => {
            "add yourself to the kvm group (sudo usermod -aG kvm $USER) and log in again"
        }
        // No /dev/kvm, or no KVM behind it.
        _ if host.arch == Arch::X86_64 => {
            "turn on virtualization (Intel VT-x, or AMD-V, also named SVM) in this host's firmware \
             (BIOS/UEFI) settings; where it is on, load KVM (sudo modprobe kvm_intel, or kvm_amd \
             on an AMD CPU)"
        }
        _ => "use a kernel with KVM, on a host whose firmware leaves virtualization to it",
    }
}

/// What is wrong with the Windows Hypervisor Platform by its answer `present`
/// (`crate::os::whpx_present`), and what turns it on; None where a hypervisor runs. `reims-ctl
/// doctor` says it, and so does a VM's start, whose QEMU would say "WHPX: No accelerator found"
/// alone.
pub fn whpx_problem(present: Option<bool>) -> Option<&'static str> {
    match present {
        Some(true) => None,
        Some(false) => Some(
            "the Windows Hypervisor Platform is on, but no hypervisor runs: restart Windows if \
             you have just turned it on; otherwise turn virtualization (VT-x or AMD-V) on in the \
             PC's firmware settings",
        ),
        None => Some(
            "the Windows Hypervisor Platform, which x86-64 VMs run on, is off: turn it on in \
             Windows Features (optionalfeatures), then restart Windows. If you have just turned \
             it on, it works after the restart",
        ),
    }
}

impl fmt::Display for Profile {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.id())
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    thread_local! {
        /// What [`cpu_brand`] answers on this test's thread, where set: [`with_cpu_brand`].
        pub(crate) static BRAND: std::cell::RefCell<Option<Option<String>>> =
            const { std::cell::RefCell::new(None) };
    }

    thread_local! {
        /// What [`cpu_vendor`] answers on this test's thread.
        pub(crate) static VENDOR: std::cell::Cell<&'static str> =
            const { std::cell::Cell::new("GenuineIntel") };
    }

    thread_local! {
        /// What [`has_avx2`] answers on this test's thread, where set: [`with_avx2`].
        pub(crate) static AVX2: std::cell::RefCell<Option<Option<bool>>> =
            const { std::cell::RefCell::new(None) };
    }

    thread_local! {
        /// What /proc/cpuinfo says to [`cpu_runs_arm64`] on this test's thread:
        /// [`with_arm64_features`].
        pub(crate) static CPUINFO: std::cell::RefCell<Option<String>> =
            const { std::cell::RefCell::new(None) };
    }

    thread_local! {
        /// How an open of /dev/kvm fails on this test's thread, where set: [`with_no_kvm`].
        pub(crate) static KVM: std::cell::Cell<Option<std::io::ErrorKind>> =
            const { std::cell::Cell::new(None) };
    }

    /// Runs `f` on a host whose /dev/kvm doesn't open, for `why`, on this thread.
    pub(crate) fn with_no_kvm<T>(why: std::io::ErrorKind, f: impl FnOnce() -> T) -> T {
        let old = KVM.with(|k| k.replace(Some(why)));
        let out = f();
        KVM.with(|k| k.set(old));
        out
    }

    /// Runs `f` on a CPU to which Linux gives `features`, for [`cpu_runs_arm64`] on this thread.
    pub(crate) fn with_arm64_features<T>(features: &str, f: impl FnOnce() -> T) -> T {
        let cpuinfo = format!("processor\t: 0\nBogoMIPS\t: 108.00\nFeatures\t: {features}\n");
        let old = CPUINFO.with(|c| c.replace(Some(cpuinfo)));
        let out = f();
        CPUINFO.with(|c| *c.borrow_mut() = old);
        out
    }

    /// The features Linux lists for a CPU of Armv8.2 (a Cortex-A76's), which has no pointer
    /// authentication, and for one that has it (a Cortex-X4's, in part).
    pub(crate) const ARMV8_2: &str = "fp asimd evtstrm aes pmull sha1 sha2 crc32 atomics fphp \
                                      asimdhp cpuid asimdrdm lrcpc dcpop asimddp";
    pub(crate) const ARMV9: &str = "fp asimd evtstrm aes pmull sha1 sha2 crc32 atomics fphp \
                                    asimdhp cpuid asimdrdm jscvt fcma lrcpc dcpop paca pacg";

    /// An arm64 Linux host's CPU runs arm64 macOS where /proc/cpuinfo lists both halves of pointer
    /// authentication and the atomics; without any one of them it doesn't, and the reason says
    /// what is missing and where an arm64 VM runs. Nothing is said of a cpuinfo with no features
    /// in it, nor on a host whose arm64 VMs run under HVF or TCG, whatever its CPU has.
    #[test]
    fn an_arm64_linux_cpu_without_pointer_authentication_runs_no_arm64_macos() {
        let on = |os, arch, features: &str| {
            with_arm64_features(features, || arm64_cpu_problem(Host { os, arch }))
        };
        assert_eq!(on(Os::Linux, Arch::Aarch64, ARMV9), None);
        let why = on(Os::Linux, Arch::Aarch64, ARMV8_2).expect("refused");
        for word in [
            "pointer authentication",
            "KVM",
            "Apple silicon Mac",
            "x86-64",
        ] {
            assert!(why.contains(word), "{why}");
        }
        for lacks in ["paca", "pacg", "atomics"] {
            let others: Vec<&str> = (ARMV9.split_whitespace()).filter(|f| *f != lacks).collect();
            let why = on(Os::Linux, Arch::Aarch64, &others.join(" "));
            assert!(why.is_some(), "{lacks}");
        }
        for (os, arch) in [
            (Os::Mac, Arch::Aarch64),
            (Os::Linux, Arch::X86_64),
            (Os::Windows, Arch::X86_64),
        ] {
            assert_eq!(on(os, arch, ARMV8_2), None);
        }
        assert_eq!(arm64_in_cpuinfo("processor\t: 0\n"), None);
        let linux = Host {
            os: Os::Linux,
            arch: Arch::Aarch64,
        };
        assert_eq!(arm64_cpu_line(linux), None, "no cpuinfo");
    }

    /// Runs `f` with [`has_avx2`] answering `avx2` on this thread: a fake of the CPU's features.
    pub(crate) fn with_avx2<T>(avx2: Option<bool>, f: impl FnOnce() -> T) -> T {
        let old = AVX2.with(|a| a.replace(Some(avx2)));
        let out = f();
        AVX2.with(|a| *a.borrow_mut() = old);
        out
    }

    /// A Linux host gives VMs AES where its /proc/cpuinfo's flags list `aes`, and none where they
    /// don't, `vaes` alone among them; where there is no cpuinfo, or no flags line in it, that
    /// can't be told.
    #[test]
    fn the_host_s_aes_is_read_from_its_cpu_flags() {
        let aes = |flags: &str| {
            let cpuinfo = format!("processor\t: 0\nflags\t\t: {flags}\nbugs\t\t: none\n");
            aes_in_cpuinfo(Some(&cpuinfo))
        };
        assert_eq!(aes("fpu sse2 aes avx"), Some(true));
        assert_eq!(aes("fpu sse2 avx vaes"), Some(false));
        assert_eq!(aes_in_cpuinfo(Some("processor\t: 0\n")), None);
        assert_eq!(aes_in_cpuinfo(None), None);
    }

    /// An x86-64 VM of macOS 13 or later is refused on a CPU without AVX2, naming AVX2, the CPU
    /// and what needs it, the system libraries; macOS 12, a CPU with AVX2 and a host other than
    /// x86-64 are not. Doctor's reason names every macOS from 13.
    #[test]
    fn macos_13_and_later_is_refused_on_a_cpu_without_avx2() {
        let ivy = "Intel(R) Xeon(R) CPU E5-2697 v2 @ 2.70GHz";
        for major in [13, 14, 15, 26] {
            let why = with_cpu_brand(Some(ivy), || with_avx2(Some(false), || without_avx2(major)));
            let why = why.expect("refused");
            assert!(
                why.starts_with(&format!("x86-64 macOS {major} needs a CPU with AVX2")),
                "{why}"
            );
            assert!(
                why.contains("system libraries are built for CPUs with AVX2 alone"),
                "{why}"
            );
            let cpu = format!("this host's CPU, {ivy}, has none");
            assert!(why.contains(&cpu), "{why}");
        }
        assert_eq!(with_avx2(Some(false), || without_avx2(12)), None);
        assert_eq!(with_avx2(Some(true), || without_avx2(13)), None);
        assert_eq!(with_avx2(None, || without_avx2(26)), None);
        let unnamed = with_cpu_brand(None, || with_avx2(Some(false), || without_avx2(26)));
        assert!(unnamed.unwrap().contains("this host's CPU has none"));
        let from = with_avx2(Some(false), without_avx2_from).expect("refused");
        assert!(
            from.starts_with("x86-64 macOS 13 and later need a CPU with AVX2"),
            "{from}"
        );
        assert_eq!(with_avx2(Some(true), without_avx2_from), None);
    }

    /// On a host whose CPU lacks AVX2 the guest's CPU names the newest model the host's CPU has
    /// every feature of, its IBRS variant where the host has IBRS, adds each feature of
    /// reims-ctl's own model that the host has and that model lacks, and leaves out reims-ctl's
    /// own flags whose feature the host lacks: nothing on the line is a feature the host lacks.
    /// A host with AVX2 keeps reims-ctl's model. The hosts are CPUs without AVX2, their features
    /// from Intel's and AMD's lists: an Ivy Bridge-EP Xeon, a Sandy Bridge-EP Xeon, an AMD FX
    /// (Piledriver, with no x2APIC, TSC deadline timer or IBRS), a Pentium Gold of the Coffee
    /// Lake generation, which has no AVX, and a Core i7 of the Nehalem generation.
    #[test]
    fn a_host_without_avx2_gets_the_newest_model_it_is() {
        let model = |has: &[&str]| model_without_avx2(&|f| has.contains(&f)).unwrap();
        let flags = |m: &HostModel| m.flags.join(",");
        let drop = |m: &HostModel| m.drop.join(",");
        let nehalem = ["ssse3", "sse4.2", "popcnt", "rdtscp"];
        let westmere = [&nehalem[..], &["aes", "pclmulqdq", "arat", "spec-ctrl"]].concat();
        let sandy = [
            &westmere[..],
            &["avx", "xsave", "xsaveopt", "x2apic", "tsc-deadline", "pcid"],
        ]
        .concat();
        let ivy_ep = [&sandy[..], &["f16c", "rdrand", "fsgsbase", "smep", "erms"]].concat();
        let ivy = model(&ivy_ep);
        assert_eq!(ivy.name, "IvyBridge-IBRS");
        assert_eq!(flags(&ivy), "+pcid");
        assert_eq!(drop(&ivy), "");
        let sandy = model(&sandy);
        assert_eq!(sandy.name, "SandyBridge-IBRS");
        assert_eq!(flags(&sandy), "+pcid");
        assert_eq!(drop(&sandy), "");
        let fx = [
            &nehalem[..],
            &[
                "aes",
                "pclmulqdq",
                "arat",
                "avx",
                "xsave",
                "xsaveopt",
                "f16c",
            ],
            &["fma", "bmi1", "abm", "3dnowprefetch"],
        ]
        .concat();
        let fx = model(&fx);
        assert_eq!(fx.name, "Westmere");
        assert_eq!(
            flags(&fx),
            "+fma,+bmi1,+abm,+3dnowprefetch,+f16c,+avx,+xsave,+xsaveopt,+rdtscp"
        );
        assert_eq!(drop(&fx), "");
        let pentium = [
            &westmere[..],
            &[
                "x2apic",
                "tsc-deadline",
                "pcid",
                "movbe",
                "rdrand",
                "rdseed",
            ],
            &[
                "fsgsbase",
                "smep",
                "smap",
                "erms",
                "invpcid",
                "adx",
                "3dnowprefetch",
            ],
            &["xsave", "xsaveopt", "xsavec", "xgetbv1"],
        ]
        .concat();
        let pentium = model(&pentium);
        assert_eq!(pentium.name, "Westmere-IBRS");
        assert_eq!(
            flags(&pentium),
            "+pcid,+movbe,+3dnowprefetch,+invpcid,+rdseed,+adx,+smap,+xsavec,+xgetbv1,\
             +rdrand,+fsgsbase,+smep,+erms,+xsave,+xsaveopt,+rdtscp,+x2apic,+tsc-deadline"
        );
        assert_eq!(drop(&pentium), "+avx");
        let nehalem = model(&nehalem);
        assert_eq!(nehalem.name, "Nehalem");
        assert_eq!(flags(&nehalem), "+rdtscp");
        assert_eq!(drop(&nehalem), "+avx,+aes,+xsave,+xsaveopt");
        let haswell = [&ivy_ep[..], &["avx2", "fma", "bmi1", "bmi2", "movbe"]].concat();
        assert_eq!(model_without_avx2(&|f| haswell.contains(&f)), None);
    }

    #[test]
    fn crypto_features_follow_host_cpuid_and_prerequisites() {
        let pick = |has: &[&str]| crypto_features(&|f| has.contains(&f));
        assert!(pick(&[]).is_empty());
        assert!(pick(&["avx", "aes", "pclmulqdq"]).is_empty());
        assert_eq!(pick(&["sha-ni"]), ["sha-ni"]);
        assert_eq!(
            pick(&["avx", "aes", "pclmulqdq", "sha-ni", "vaes", "vpclmulqdq"]),
            ["sha-ni", "vaes", "vpclmulqdq"]
        );
        assert!(pick(&["vaes", "aes"]).is_empty());
        assert!(pick(&["vaes", "avx"]).is_empty());
        assert!(pick(&["vpclmulqdq", "pclmulqdq"]).is_empty());
        assert!(pick(&["vpclmulqdq", "avx"]).is_empty());

        // The live answer is the host CPU's: on x86-64 the features std's own CPUID detection
        // finds (which names SHA-NI `sha`), with the same prerequisites, so a bit missed or added
        // fails here; on another host, none.
        let live = host_crypto_features();
        #[cfg(target_arch = "x86_64")]
        {
            use std::arch::is_x86_feature_detected;
            let mut cpuid = Vec::new();
            if is_x86_feature_detected!("sha") {
                cpuid.push("sha-ni");
            }
            if is_x86_feature_detected!("vaes")
                && is_x86_feature_detected!("aes")
                && is_x86_feature_detected!("avx")
            {
                cpuid.push("vaes");
            }
            if is_x86_feature_detected!("vpclmulqdq")
                && is_x86_feature_detected!("pclmulqdq")
                && is_x86_feature_detected!("avx")
            {
                cpuid.push("vpclmulqdq");
            }
            assert_eq!(live, cpuid);
        }
        #[cfg(not(target_arch = "x86_64"))]
        assert!(live.is_empty());
    }

    /// This host's AVX-512 state offsets: none where its XCR0 lacks bits 5 to 7 or the host is
    /// not x86-64 Linux or Windows, and where it has them, the opmask's, ZMM_Hi256's and
    /// Hi16_ZMM's, each past the one before, as both Intel's layout and Zen 4's put them.
    #[test]
    fn avx512_state_offsets_ascend_where_xcr0_has_them_and_are_none_elsewhere() {
        let live = avx512_xstate_offsets();
        #[cfg(all(
            any(target_os = "linux", target_os = "windows"),
            target_arch = "x86_64"
        ))]
        {
            use std::arch::x86_64::{__cpuid_count, _xgetbv};
            let osxsave = __cpuid_count(1, 0).ecx & (1 << 27) != 0;
            // SAFETY: XGETBV is valid when OSXSAVE is set.
            let xcr0_has_them = osxsave && (unsafe { _xgetbv(0) } & 0xe0 == 0xe0);
            match live {
                Some(o) => {
                    assert!(xcr0_has_them, "{o:?}");
                    assert!(0 < o[0] && o[0] < o[1] && o[1] < o[2], "{o:?}");
                }
                None => assert!(!xcr0_has_them),
            }
        }
        #[cfg(not(all(
            any(target_os = "linux", target_os = "windows"),
            target_arch = "x86_64"
        )))]
        assert_eq!(live, None);
    }

    /// Runs `f` with [`cpu_vendor`] answering `vendor` on this thread.
    pub(crate) fn with_cpu_vendor<T>(vendor: &'static str, f: impl FnOnce() -> T) -> T {
        let old = VENDOR.with(|v| v.replace(vendor));
        let out = f();
        VENDOR.with(|v| v.set(old));
        out
    }

    /// Runs `f` with [`cpu_brand`] answering `brand` on this thread.
    pub(crate) fn with_cpu_brand<T>(brand: Option<&str>, f: impl FnOnce() -> T) -> T {
        let old = BRAND.with(|b| b.replace(Some(brand.map(String::from))));
        let out = f();
        BRAND.with(|b| *b.borrow_mut() = old);
        out
    }

    /// The brand string is CPUID's, with the padding Intel's older CPUs put before it gone; a
    /// host other than x86-64 has none.
    #[test]
    fn the_cpu_brand_is_cpuids_trimmed() {
        let brand = cpuid_brand();
        if cfg!(target_arch = "x86_64") {
            let b = brand.expect("an x86-64 CPU names itself");
            assert_eq!(b, b.trim(), "{b:?}");
            assert!(!b.contains('\0'), "{b:?}");
        } else {
            assert_eq!(brand, None);
        }
    }

    /// The name ends at its first NUL, whatever is behind that: a NUL in it is one in QEMU's `-cpu`,
    /// and no program can be started with one in an argument.
    #[test]
    fn a_cpus_name_ends_at_its_first_nul() {
        let padded = |s: &str| {
            let mut bytes = s.as_bytes().to_vec();
            bytes.resize(48, 0);
            bytes
        };
        let amd = Some("AMD Custom APU 0405".to_string());
        assert_eq!(brand_in(&padded("AMD Custom APU 0405")), amd);
        assert_eq!(brand_in(&padded("AMD Custom APU 0405\0Graphics  \0")), amd);
        assert_eq!(brand_in(&padded("\0 AMD Custom APU 0405 \0 x")), amd);
        let intel = "       Intel(R) Core(TM) i7-3770 CPU @ 3.40GHz";
        assert_eq!(
            brand_in(&padded(intel)).as_deref(),
            Some("Intel(R) Core(TM) i7-3770 CPU @ 3.40GHz")
        );
        let full = "AMD Ryzen 7 7840HS w/ Radeon 780M Graphics 48byt";
        assert_eq!(full.len(), 48);
        assert_eq!(brand_in(full.as_bytes()).as_deref(), Some(full));
        for nothing in ["", "   ", " \0 \0"] {
            assert_eq!(brand_in(&padded(nothing)), None);
        }
        assert_eq!(brand_in(&[]), None);
    }

    /// Linux on x86-64 runs x86-64 guests on KVM in memfd RAM, and arm64 guests on vmapple under
    /// TCG; an arm64 Mac and arm64 Linux run arm64 guests on vmapple, under HVF and KVM; an Intel
    /// Mac, Windows on arm64 and any other host run none.
    #[test]
    fn each_host_has_its_profile() {
        let linux = Host {
            os: Os::Linux,
            arch: Arch::X86_64,
        };
        assert_eq!(linux.default_profile(), Some(Profile::Q35X86_64));
        assert_eq!(
            Profile::supported_on(linux),
            [Profile::Q35X86_64, Profile::VmappleArm64]
        );
        assert!(Profile::Q35X86_64.memfd_ram(linux));
        assert!(!Profile::Q35X86_64.section_ram(linux));
        assert!(Profile::Q35X86_64.ram_whole_at_start(linux));
        assert_eq!(Profile::Q35X86_64.accel(linux), "kvm");
        let arm = Profile::VmappleArm64;
        assert_eq!(arm.accel(linux), "tcg");
        assert!(arm.memfd_ram(linux) && arm.gpu_choice(linux));
        assert!(arm.ram_whole_at_start(linux));
        assert!(arm.describe(linux).ends_with("emulated by TCG)"));
        for os in [Os::Mac, Os::Linux] {
            let host = Host {
                os,
                arch: Arch::Aarch64,
            };
            assert_eq!(
                Profile::supported_on(host),
                [Profile::VmappleArm64],
                "{os:?}"
            );
        }
        let (mac, arm_linux) = (
            Host {
                os: Os::Mac,
                arch: Arch::Aarch64,
            },
            Host {
                os: Os::Linux,
                arch: Arch::Aarch64,
            },
        );
        assert_eq!(arm.accel(mac), "hvf");
        assert!(!arm.memfd_ram(mac) && !arm.gpu_choice(mac));
        assert!(!arm.ram_whole_at_start(mac));
        assert!(arm.describe(mac).ends_with("HVF)"));
        assert_eq!(arm.accel(arm_linux), "kvm");
        assert!(arm.memfd_ram(arm_linux) && arm.gpu_choice(arm_linux));
        assert!(arm.ram_whole_at_start(arm_linux));
        assert!(arm.describe(arm_linux).ends_with("KVM)"));
        assert_eq!(
            arm.qemu_binary(),
            if cfg!(windows) {
                "qemu-system-aarch64.exe"
            } else {
                "qemu-system-aarch64"
            }
        );
        for (os, arch) in [
            (Os::Mac, Arch::X86_64),
            (Os::Windows, Arch::Aarch64),
            (Os::Other, Arch::Aarch64),
        ] {
            assert_eq!(Host { os, arch }.default_profile(), None, "{os:?} {arch:?}");
        }
    }

    /// Windows on x86-64 runs x86-64 guests on WHPX and arm64 guests under TCG, each in RAM of a
    /// shared section rather than a memfd, with a Vulkan GPU to choose.
    #[test]
    fn windows_on_x86_64_runs_vms_on_whpx() {
        let windows = Host {
            os: Os::Windows,
            arch: Arch::X86_64,
        };
        let q35 = Profile::Q35X86_64;
        let arm = Profile::VmappleArm64;
        assert_eq!(Profile::supported_on(windows), [q35, arm]);
        assert_eq!(windows.default_profile(), Some(q35));
        assert_eq!(q35.accel(windows), "whpx");
        assert!(q35.section_ram(windows) && !q35.memfd_ram(windows));
        assert!(q35.ram_whole_at_start(windows));
        assert!(q35.gpu_choice(windows));
        assert!(q35.describe(windows).ends_with("WHPX)"));
        assert_eq!(arm.accel(windows), "tcg");
        assert!(arm.section_ram(windows) && !arm.memfd_ram(windows));
        assert!(arm.ram_whole_at_start(windows));
        assert!(arm.gpu_choice(windows));
        assert!(arm.describe(windows).ends_with("emulated by TCG)"));
        assert_eq!(windows.to_string(), "Windows on x86-64");
    }

    #[cfg(all(unix, not(target_os = "macos")))]
    #[test]
    fn a_vms_environment_decides_its_screen_over_this_process() {
        let env = |v: &str| {
            BTreeMap::from(["WAYLAND_DISPLAY", "DISPLAY"].map(|k| (k.to_string(), v.to_string())))
        };
        assert!(has_screen(&env(":0")));
        assert!(!has_screen(&env("")));
    }

    /// On a Mac a window opens on the window server of this process's security session, which a
    /// signed-in user's session reaches and an SSH login's does not: X's and Wayland's variables,
    /// which AppKit reads none of, decide nothing there.
    #[cfg(target_os = "macos")]
    #[test]
    fn a_mac_has_a_screen_by_its_session_not_by_x_or_wayland() {
        let env = |v: &str| {
            BTreeMap::from(["WAYLAND_DISPLAY", "DISPLAY"].map(|k| (k.to_string(), v.to_string())))
        };
        assert_eq!(has_screen(&env(":0")), has_screen(&env("")));
        assert_eq!(has_screen(&env("")), has_screen(&BTreeMap::new()));
        assert_eq!(
            has_screen(&BTreeMap::new()),
            crate::os::session_has_graphics()
        );
    }
}
