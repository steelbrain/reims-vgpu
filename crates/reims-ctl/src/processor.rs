//! The processor an x86-64 guest's About This Mac names, from the host's CPU.
//!
//! macOS names the processor from two values of the guest's, never from CPUID's brand string:
//! Apple's processor type, SMBIOS type 131, whose high byte is the family ("Intel Core i7"), and
//! the core count `machdep.cpu.core_count` reads, which with QEMU's CPU is the VM's cores
//! ([`crate::create::cpu_layout`]), a vCPU each or two threads each, rounded up to a power of two:
//! 4 for 3 cores, 8 for 5 to 8, 16 for 9 to 16 (measured at 3 to 9 cores of one vCPU and at 8 of
//! two on macOS 26.7.2; System Information's "Total Number of Cores" is the cores themselves,
//! SMBIOS type 4's). The name is the family with that count before it, "Quad-Core Intel Core i7",
//! where Apple's table of names has that pair, and "Unknown" where it has not: the table is Intel's
//! Macs' (AppleSystemInfo's Processors.loctable), which has, among others, "Dual-Core" and
//! "Quad-Core Intel Core i3", "Dual-Core", "Quad-Core", "6-Core" and "8-Core Intel Core i5" and
//! "Intel Core i7", "6-Core", "8-Core" and "10-Core Intel Core i9", "Single-Core", "Dual-Core",
//! "Quad-Core" and "6-Core Intel Xeon", and "8-Core" to "28-Core Intel Xeon W". Only the powers of
//! two are reached, so a VM of 5 to 8 cores under the Core i3 name is "Unknown", as is one of 9 or
//! more (16 to macOS) under any but Xeon W's. About This Mac, Settings' About and System
//! Information show the same name ("x86-64 macOS guests: About This Mac", docs/qemu.md).
//!
//! OpenCore writes type 131 from its config.plist's PlatformInfo > Generic > ProcessorType, and
//! picks one itself where that is 0, as reims-util's images have it: from QEMU's CPU, model 0x5E,
//! with no family in its brand string, it picks 0x0905, Core i3, which shows as "Quad-Core Intel
//! Core i3" with 4 cores and "Unknown" with 8 (measured on macOS 26.7.2). reims-ctl writes the
//! value for the host's CPU instead, at each start ([`crate::opencore::match_processor_type`]):
//! the family its brand string states ([`Family::of`]), Intel's own words or AMD's rank of the
//! same steps, and 0, OpenCore's own pick, for a CPU that states none. A VM of 9 to 16 cores,
//! 16 cores to macOS, gets Xeon W's value whatever the host ([`XEON_W_CORES`]): Xeon W is the one
//! family Apple's table names at 16 cores, so About This Mac shows "16-Core Intel Xeon W" there
//! rather than "Unknown", on a Core or Ryzen host too. The CPU the guest runs on, its model and
//! its features, is the same whatever the value: only the name changes.

/// A family of the host's CPU that Apple has names for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Family {
    CoreI3,
    CoreI5,
    CoreI7,
    CoreI9,
    Xeon,
}

impl Family {
    /// The family a CPU's brand string states, by its words, whatever their case, "(R)" and
    /// "(TM)" aside:
    /// - Intel's "i3", "i5", "i7" and "i9", alone or before a model number ("Core(TM) i7-8700B");
    /// - Intel's newer "Core Ultra 5", "Core Ultra 7" and "Core Ultra 9", "Core Ultra X7" and "Core
    ///   Ultra X9", whose X tells of a larger GPU, and "Core 3" to "Core 7", as the same steps;
    /// - "Xeon", and AMD's "Threadripper" and "EPYC", as Xeon;
    /// - AMD's "Ryzen 3", "Ryzen 5", "Ryzen 7" and "Ryzen 9", "AI" and "PRO" between the two
    ///   words read past ("Ryzen AI 9 HX 370"), as i3 to i9, the same rank.
    ///
    /// None for any other: a Pentium, a Celeron, a Core 2, an Athlon, an "AI Max+".
    pub fn of(brand: &str) -> Option<Family> {
        let words: Vec<String> = brand
            .to_ascii_lowercase()
            .replace("(r)", " ")
            .replace("(tm)", " ")
            .split(|c: char| c.is_whitespace() || c == '-')
            .filter(|w| !w.is_empty())
            .map(String::from)
            .collect();
        let has = |w: &str| words.iter().any(|x| x == w);
        if has("xeon") || has("threadripper") || has("epyc") {
            return Some(Family::Xeon);
        }
        let rank = |w: &str| match w {
            "3" | "i3" => Some(Family::CoreI3),
            "5" | "i5" => Some(Family::CoreI5),
            "7" | "i7" => Some(Family::CoreI7),
            "9" | "i9" => Some(Family::CoreI9),
            _ => None,
        };
        if let Some(f) = words
            .iter()
            .find_map(|w| w.starts_with('i').then(|| rank(w)).flatten())
        {
            return Some(f);
        }
        // The rank after "Core" ("Ultra" read past) or "Ryzen" ("AI" and "PRO" read past).
        words.iter().enumerate().find_map(|(i, w)| {
            let skip: &[&str] = match w.as_str() {
                "core" => &["ultra"],
                "ryzen" => &["ai", "pro"],
                _ => return None,
            };
            let next = words[i + 1..]
                .iter()
                .find(|x| !skip.contains(&x.as_str()))?;
            rank(next.strip_prefix('x').unwrap_or(next))
        })
    }

    /// Apple's processor type for the family, in a guest of `cores` cores: a value Intel's Macs
    /// had, whose family Apple's table names at the core count macOS reads, `cores` rounded up to
    /// a power of two, where any of the family's types is named there. A Xeon is "Intel Xeon",
    /// 0x0501, up to 4 cores, and "Intel Xeon W", 0x0F01, from 5: macOS counts 5 to 8 cores as 8
    /// cores, which "Intel Xeon" has no name for and "Intel Xeon W" has.
    pub fn processor_type(self, cores: u32) -> u16 {
        match self {
            Family::CoreI3 => 0x0909,
            Family::CoreI5 => 0x0609,
            Family::CoreI7 => 0x0709,
            Family::CoreI9 => 0x1009,
            Family::Xeon if cores <= 4 => 0x0501,
            Family::Xeon => 0x0F01,
        }
    }
}

/// The counts of cores macOS counts as 16, at which Apple's table names Xeon W ("16-Core Intel
/// Xeon W") and no other family: a VM of one of them gets Xeon W's value on every host.
pub const XEON_W_CORES: std::ops::RangeInclusive<u32> = 9..=16;

/// The ProcessorType an x86-64 VM of `cores` cores gets on a host whose CPU's brand string is
/// `brand`: Xeon W's, 0x0F01, for [`XEON_W_CORES`] whatever the host; otherwise its family's
/// ([`Family::processor_type`]), or 0, OpenCore's own pick, where it states none or the host
/// gives none.
pub fn processor_type(brand: Option<&str>, cores: u32) -> u16 {
    if XEON_W_CORES.contains(&cores) {
        return Family::Xeon.processor_type(cores);
    }
    brand
        .and_then(Family::of)
        .map_or(0, |f| f.processor_type(cores))
}

/// Whether [`processor_type`]'s value for `brand` at `cores` cores names the host's own family:
/// false where [`XEON_W_CORES`] gives a host of another family, or of none, Xeon W.
pub fn names_the_hosts_family(brand: Option<&str>, cores: u32) -> bool {
    !XEON_W_CORES.contains(&cores) || brand.and_then(Family::of) == Some(Family::Xeon)
}

/// Apple's name for the family of a processor type, as About This Mac shows it after the core
/// count: "Intel Core i7"; None for 0 and any type reims-ctl does not write.
pub fn family_name(processor_type: u16) -> Option<&'static str> {
    Some(match processor_type >> 8 {
        0x09 => "Intel Core i3",
        0x06 => "Intel Core i5",
        0x07 => "Intel Core i7",
        0x10 => "Intel Core i9",
        0x05 => "Intel Xeon",
        0x0F => "Intel Xeon W",
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Each brand string to the family it states: Intel's words from the first Core i7 to Core
    /// Ultra, Xeon's, and AMD's Ryzen ranks, Threadripper and EPYC; None where it states none.
    #[test]
    fn a_brand_string_states_its_family() {
        use Family::*;
        let cases: &[(&str, Option<Family>)] = &[
            (
                "Intel(R) Core(TM) i7 CPU         920  @ 2.67GHz",
                Some(CoreI7),
            ),
            ("Intel(R) Core(TM) i3-8100B CPU @ 3.60GHz", Some(CoreI3)),
            ("Intel(R) Core(TM) i5-1035G1 CPU @ 1.00GHz", Some(CoreI5)),
            ("Intel(R) Core(TM) i7-8700B CPU @ 3.20GHz", Some(CoreI7)),
            ("12th Gen Intel(R) Core(TM) i7-12700H", Some(CoreI7)),
            ("13th Gen Intel(R) Core(TM) i9-13900H", Some(CoreI9)),
            ("Intel(R) Core(TM) Ultra 5 125H", Some(CoreI5)),
            ("Intel(R) Core(TM) Ultra 7 155H", Some(CoreI7)),
            ("Intel(R) Core(TM) Ultra 9 275HX", Some(CoreI9)),
            ("Intel(R) Core(TM) Ultra X7 358H", Some(CoreI7)),
            ("Intel(R) Core(TM) Ultra X9 388H", Some(CoreI9)),
            ("Intel(R) Core(TM) 3 100U", Some(CoreI3)),
            ("Intel(R) Core(TM) 7 150U", Some(CoreI7)),
            ("Intel(R) Xeon(R) W-2145 CPU @ 3.70GHz", Some(Xeon)),
            ("Intel(R) Xeon(R) CPU E5-2680 v4 @ 2.40GHz", Some(Xeon)),
            ("Intel(R) Xeon(R) Gold 6338 CPU @ 2.00GHz", Some(Xeon)),
            ("AMD Ryzen 3 3200G with Radeon Vega Graphics", Some(CoreI3)),
            ("AMD Ryzen 5 5600X 6-Core Processor", Some(CoreI5)),
            ("AMD Ryzen 5 PRO 4650G with Radeon Graphics", Some(CoreI5)),
            ("AMD Ryzen 7 7840HS w/ Radeon 780M Graphics", Some(CoreI7)),
            ("AMD Ryzen 7 8745H w/ Radeon 780M Graphics", Some(CoreI7)),
            ("AMD Ryzen 9 7950X 16-Core Processor", Some(CoreI9)),
            ("AMD Ryzen AI 9 HX 370 w/ Radeon 890M", Some(CoreI9)),
            ("AMD Ryzen AI 7 PRO 360 w/ Radeon 880M", Some(CoreI7)),
            ("AMD Ryzen Threadripper PRO 5995WX 64-Cores", Some(Xeon)),
            ("AMD EPYC 7763 64-Core Processor", Some(Xeon)),
            ("Intel(R) Core(TM)2 Duo CPU     E8400  @ 3.00GHz", None),
            ("Intel(R) Core(TM) m3-7Y30 CPU @ 1.00GHz", None),
            ("Intel(R) Pentium(R) Gold 7505 @ 2.00GHz", None),
            ("Intel(R) Celeron(R) N4020 CPU @ 1.10GHz", None),
            ("Intel(R) N100", None),
            ("AMD Athlon Silver 3050U with Radeon Graphics", None),
            ("AMD Ryzen AI Max+ 395 w/ Radeon 8060S", None),
            ("AMD Ryzen Z1 Extreme", None),
            ("Intel Core Processor (Skylake, IBRS, no TSX)", None),
            ("", None),
        ];
        for (brand, family) in cases {
            assert_eq!(Family::of(brand), *family, "{brand:?}");
        }
    }

    /// The value for each family, which Apple's table names: Core i3 to i9 by their family's
    /// type at up to 8 cores, a Xeon as "Intel Xeon" up to 4 cores and "Intel Xeon W" from 5;
    /// 0 where the host states no family, or gives no brand string.
    #[test]
    fn each_family_has_its_processor_type() {
        let i7 = Some("AMD Ryzen 7 7840HS w/ Radeon 780M Graphics");
        assert_eq!(processor_type(i7, 8), 0x0709);
        assert_eq!(processor_type(i7, 4), 0x0709);
        assert_eq!(
            processor_type(Some("13th Gen Intel(R) Core(TM) i9-13900H"), 8),
            0x1009
        );
        assert_eq!(
            processor_type(Some("Intel(R) Core(TM) i3-8100B"), 4),
            0x0909
        );
        assert_eq!(
            processor_type(Some("Intel(R) Core(TM) Ultra 5 125H"), 6),
            0x0609
        );
        let xeon = Some("Intel(R) Xeon(R) W-2145 CPU @ 3.70GHz");
        assert_eq!(processor_type(xeon, 1), 0x0501);
        assert_eq!(processor_type(xeon, 4), 0x0501);
        assert_eq!(processor_type(xeon, 5), 0x0F01);
        assert_eq!(processor_type(xeon, 6), 0x0F01);
        assert_eq!(processor_type(xeon, 8), 0x0F01);
        assert_eq!(processor_type(Some("Intel(R) Pentium(R) Gold 7505"), 4), 0);
        assert_eq!(processor_type(None, 8), 0);
        for t in [0x0909, 0x0609, 0x0709, 0x1009, 0x0501, 0x0F01] {
            assert!(family_name(t).is_some(), "{t:#06x}");
        }
        assert_eq!(family_name(0), None);
    }

    /// A VM of 9 to 16 cores, which macOS counts as 16, gets Xeon W's type on every host,
    /// as Apple's table names no other family at 16 cores: a Core host's 8 cores keep its own
    /// family, 9, 10 and 16 are "16-Core Intel Xeon W", and 17, 32 cores to macOS, which no family
    /// is named at, is its own family's again ("Unknown"). A host of no family gets Xeon W there
    /// too, and a Xeon host's types are the same as before.
    #[test]
    fn a_vm_of_9_to_16_cores_is_named_xeon_w_on_every_host() {
        let ultra9 = Some("Intel(R) Core(TM) Ultra 9 275HX");
        let i7 = Some("AMD Ryzen 7 7840HS w/ Radeon 780M Graphics");
        for (cpus, ultra, ryzen) in [
            (8, 0x1009, 0x0709),
            (9, 0x0F01, 0x0F01),
            (10, 0x0F01, 0x0F01),
            (16, 0x0F01, 0x0F01),
            (17, 0x1009, 0x0709),
        ] {
            assert_eq!(processor_type(ultra9, cpus), ultra, "{cpus}");
            assert_eq!(processor_type(i7, cpus), ryzen, "{cpus}");
            let own = !(9..=16).contains(&cpus);
            assert_eq!(names_the_hosts_family(ultra9, cpus), own, "{cpus}");
            assert_eq!(names_the_hosts_family(i7, cpus), own, "{cpus}");
        }
        assert_eq!(family_name(0x0F01), Some("Intel Xeon W"));
        let pentium = Some("Intel(R) Pentium(R) Gold 7505");
        assert_eq!(processor_type(pentium, 8), 0);
        assert_eq!(processor_type(pentium, 12), 0x0F01);
        assert_eq!(processor_type(None, 16), 0x0F01);
        assert!(!names_the_hosts_family(None, 16));
        let xeon = Some("Intel(R) Xeon(R) W-2145 CPU @ 3.70GHz");
        for cpus in [9, 16, 17] {
            assert_eq!(processor_type(xeon, cpus), 0x0F01, "{cpus}");
            assert!(names_the_hosts_family(xeon, cpus), "{cpus}");
        }
    }

    /// A VM asking for 16 vCPUs on a host whose process may run on 8 gets 8
    /// (crate::create::vm_cpus), which a start names the processor for: a Core host's own family,
    /// not the Xeon W of 16.
    #[test]
    fn a_vm_given_the_hosts_cpus_is_named_for_the_count_it_gets() {
        let ultra9 = Some("Intel(R) Core(TM) Ultra 9 275HX");
        let cpus = crate::create::vm_cpus(16, 8);
        assert_eq!(processor_type(ultra9, cpus), 0x1009);
        assert!(names_the_hosts_family(ultra9, cpus));
    }

    /// A VM of 16 vCPUs on a host of 8 cores with two threads each is named for its 8 cores
    /// ([`crate::create::cpu_layout`]): the Ryzen 7's own family, not the Xeon W of 16.
    #[test]
    fn a_vm_of_cores_of_two_threads_is_named_for_its_cores() {
        let i7 = Some("AMD Ryzen 7 7840HS w/ Radeon 780M Graphics");
        let host = crate::create::HostCores {
            performance: 8,
            efficiency: 0,
        };
        let cores = crate::create::cpu_layout(16, None, 16, Some(host)).cores;
        assert_eq!(processor_type(i7, cores), 0x0709);
        assert!(names_the_hosts_family(i7, cores));
    }
}
