//! How fast the host's CPUs run that run the guest's, for the minute's line of late frames
//! (reims-vgpu's `graphics::late_frames`): a guest that hands its frames over late may be one whose
//! host holds its CPUs' clock down to save power.
//!
//! For each of QEMU's vCPU threads, named as `crate::pacing` knows them:
//! - the CPU it last ran on: field 39 of `/proc/self/task/<tid>/stat`;
//! - that CPU's clock now, its `cpufreq/scaling_cur_freq`, as a share of the highest it can have
//!   (`cpuinfo_max_freq`, which a CPU may reach on one core alone).
//!
//! Without the files (a kernel with no driver of the frequency, a VM as the host) nothing is said.
//! The clock moves within 10 to 25 ms under `intel_pstate` and `amd-pstate-epp`. On a Ryzen 7 7840HS
//! it went with the speed of a loop as the loop came and went (correlation 0.81, 2026-12-29).
//!
//! The files are opened at the counts' thread's look, once a minute, and kept open
//! ([`open_vcpu_clocks`]). A read ([`each_vcpu_clock`]) opens none and makes no allocation: two
//! `pread`s for each vCPU. With 8 vCPUs a read takes 0.14 ms in the middle and opening the files
//! 1.3 ms, on a Ryzen 7 7840HS with other programs running (`tests::a_read_s_cost`, 2026-12-29).

use std::fs::File;
use std::os::unix::fs::FileExt as _;
use std::path::Path;

use crate::core::sync::Mutex;
use crate::pacing::is_vcpu;

/// The process's threads.
const THREADS: &str = "/proc/self/task";

/// The host's CPUs.
const CPUS: &str = "/sys/devices/system/cpu";

/// The files held open; `None` before the first look.
static CLOCKS: Mutex<Option<Clocks>> = Mutex::new(None);

/// Finds the vCPU threads, and opens what [`each_vcpu_clock`] reads.
pub fn open_vcpu_clocks() {
    let clocks = Clocks::open(Path::new(THREADS), Path::new(CPUS));
    // The files held before are closed with no lock held.
    let before = std::mem::replace(&mut *CLOCKS.lock(), clocks);
    drop(before);
}

/// Hands `take` the clock of the CPU each vCPU thread last ran on, in percent of that CPU's
/// highest. None before [`open_vcpu_clocks`], and where the kernel does not say.
pub fn each_vcpu_clock(take: impl FnMut(u32)) {
    if let Some(clocks) = &*CLOCKS.lock() {
        clocks.each(take);
    }
}

/// The files, open.
struct Clocks {
    /// Each vCPU thread's `stat`.
    threads: Vec<File>,
    /// Each CPU's `scaling_cur_freq` and its highest clock, by its number; `None` for one that has
    /// none.
    cpus: Vec<Option<(File, u64)>>,
}

impl Clocks {
    /// Those of the vCPUs among `threads` and of the CPUs under `cpus`; `None` where there are none
    /// of the two.
    fn open(threads: &Path, cpus: &Path) -> Option<Clocks> {
        let entries = |dir: &Path| std::fs::read_dir(dir).into_iter().flatten().flatten();
        let threads: Vec<File> = entries(threads)
            .map(|entry| entry.path())
            .filter(|thread| {
                std::fs::read_to_string(thread.join("comm"))
                    .is_ok_and(|name| is_vcpu(name.trim_end()))
            })
            .filter_map(|thread| File::open(thread.join("stat")).ok())
            .collect();
        if threads.is_empty() {
            return None;
        }
        let mut by_number = Vec::new();
        for entry in entries(cpus) {
            let name = entry.file_name();
            let number =
                (name.to_str()).and_then(|name| name.strip_prefix("cpu")?.parse::<usize>().ok());
            let Some(number) = number else {
                continue;
            };
            let of = entry.path().join("cpufreq");
            let highest = (std::fs::read_to_string(of.join("cpuinfo_max_freq")).ok())
                .and_then(|khz| khz.trim().parse::<u64>().ok())
                .filter(|&khz| khz > 0);
            let clock = File::open(of.join("scaling_cur_freq")).ok().zip(highest);
            if clock.is_none() {
                continue;
            }
            if by_number.len() <= number {
                by_number.resize_with(number + 1, || None);
            }
            if let Some(slot) = by_number.get_mut(number) {
                *slot = clock;
            }
        }
        (!by_number.is_empty()).then_some(Clocks {
            threads,
            cpus: by_number,
        })
    }

    /// [`each_vcpu_clock`]. A thread that ended is passed over.
    fn each(&self, mut take: impl FnMut(u32)) {
        for thread in &self.threads {
            let clock = read(thread, |stat| {
                let (_, fields) = stat.rsplit_once(')')?;
                // The fields after the name start at field 3, the state.
                let cpu: usize = fields.split_ascii_whitespace().nth(36)?.parse().ok()?;
                let (clock, highest) = self.cpus.get(cpu)?.as_ref()?;
                let khz = read(clock, |khz| khz.trim().parse::<u64>().ok())?;
                u32::try_from(khz.saturating_mul(100) / highest).ok()
            });
            if let Some(percent) = clock {
                take(percent.min(100));
            }
        }
    }
}

/// What `of` makes of `file`'s text from its start: a kernel's file, whose text is made anew at
/// each read from there.
fn read<T>(file: &File, of: impl FnOnce(&str) -> Option<T>) -> Option<T> {
    let mut text = [0; 1024];
    let length = file.read_at(&mut text, 0).ok()?;
    of(std::str::from_utf8(text.get(..length)?).ok()?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::platform::os::Clock as _;

    /// The clock is that of the CPU each vCPU thread last ran on, whatever its name holds, in
    /// percent of that CPU's own highest; and there is none where the kernel has no such file
    #[test]
    fn a_vcpu_s_clock_is_that_of_the_cpu_it_last_ran_on() {
        let root = std::env::temp_dir().join(format!("rvg-vcpu-clock-{}", std::process::id()));
        let (threads, cpus) = (root.join("task"), root.join("cpu"));
        let put = |file: &str, text: &str| {
            let file = root.join(file);
            std::fs::create_dir_all(file.parent().unwrap()).unwrap();
            std::fs::write(file, format!("{text}\n")).unwrap();
        };
        // Fields 3 to 38, then field 39, the CPU, and two after it.
        let thread = |id: u32, name: &str, cpu: u32| {
            put(&format!("task/{id}/comm"), name);
            let fields = "0 ".repeat(35);
            put(
                &format!("task/{id}/stat"),
                &format!("{id} ({name}) S {fields}{cpu} 7 7"),
            );
        };
        thread(1, "qemu (a) b", 1);
        thread(2, "CPU 0/KVM", 0);
        thread(3, "CPU 1/RS", 11);
        put("cpu/cpufreq/boost", "1");
        assert!(Clocks::open(&threads, &cpus).is_none(), "no clock");
        for (cpu, now, highest) in [(0, 2_500_000, 5_000_000), (11, 3_000_000, 4_000_000)] {
            let file = |name: &str| format!("cpu/cpu{cpu}/cpufreq/{name}");
            put(&file("scaling_cur_freq"), &now.to_string());
            put(&file("cpuinfo_max_freq"), &highest.to_string());
        }
        let clocks = Clocks::open(&threads, &cpus).unwrap();
        let read = || {
            let mut read = Vec::new();
            clocks.each(|percent| read.push(percent));
            read.sort_unstable();
            read
        };
        assert_eq!(read(), [50, 75]);
        // It moved to the other CPU, whose clock fell; a clock above the highest is all of it.
        thread(2, "CPU 0/KVM", 11);
        put("cpu/cpu11/cpufreq/scaling_cur_freq", "1000000");
        assert_eq!(read(), [25, 25], "read anew");
        put("cpu/cpu11/cpufreq/scaling_cur_freq", "4100000");
        assert_eq!(read(), [100, 100]);
        thread(3, "CPU 1/RS", 5);
        assert_eq!(read(), [100], "a CPU with no clock");
        std::fs::remove_dir_all(root.join("task/3")).unwrap();
        std::fs::remove_dir_all(root.join("task/2")).unwrap();
        assert!(Clocks::open(&threads, &cpus).is_none(), "no vCPU");
        std::fs::remove_dir_all(&root).unwrap();
    }

    /// What a read costs with the threads of 8 vCPUs
    #[test]
    #[ignore = "a measurement, not a check"]
    fn a_read_s_cost() {
        let stop = std::sync::Arc::new(std::sync::Barrier::new(9));
        let threads: Vec<_> = (0..8)
            .map(|n| {
                let stop = std::sync::Arc::clone(&stop);
                std::thread::Builder::new()
                    .name(format!("CPU {n}/KVM"))
                    .spawn(move || stop.wait())
                    .unwrap()
            })
            .collect();
        std::thread::sleep(std::time::Duration::from_millis(100));
        let now = || super::super::LinuxClock::new().now_mono();
        let began = now();
        open_vcpu_clocks();
        let opened = now().saturating_duration_since(began);
        let (mut took, mut read) = (Vec::new(), 0);
        for _ in 0..500 {
            std::thread::sleep(std::time::Duration::from_millis(2));
            let began = now();
            each_vcpu_clock(|_| read += 1);
            took.push(now().saturating_duration_since(began));
        }
        took.sort_unstable();
        eprintln!(
            "opening: {opened:?}; a read of {} clocks: {:?} in the middle, {:?} at most",
            read / 500,
            took[250],
            took[499]
        );
        stop.wait();
        for thread in threads {
            thread.join().unwrap();
        }
    }
}
