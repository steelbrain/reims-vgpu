//! How long the guest's CPUs waited for one of the host's, for the minute's line of late frames
//! (reims-vgpu's `graphics::late_frames`): a picture that comes late may be a guest whose CPUs
//! other programs of the host held up.
//!
//! QEMU runs each of the guest's CPUs in a thread, named as `crate::pacing` knows it. The wait is
//! the second field of the thread's `/proc/self/task/<tid>/schedstat`, the time in nanoseconds
//! since it began in which it could run and no CPU of the host took it. A thread that sleeps, as
//! that of a guest's CPU with nothing to do does, waits for none. The threads are read at each look
//! of the counts' thread, once a minute, and nothing is read between.

use std::collections::HashMap;
use std::path::Path;

use crate::core::sync::Mutex;
use crate::pacing::is_vcpu;

/// The process's threads.
const THREADS: &str = "/proc/self/task";

/// The waits last read.
static WAITS: Mutex<Waits> = Mutex::new(Waits { last: None });

/// How many milliseconds the guest's CPUs waited for one of the host's since the call before, all
/// of them together; `None` at the first call, and where the kernel tells of none.
pub fn vcpus_waited_ms() -> Option<u64> {
    WAITS.lock().rise(Path::new(THREADS))
}

/// Each vCPU thread's wait in nanoseconds as last read, by its ID; `None` before the first read.
struct Waits {
    last: Option<HashMap<String, u64>>,
}

impl Waits {
    /// The rise, in milliseconds, of the waits under `threads` since the last read, of the threads
    /// that both reads found; `None` where there is none such.
    fn rise(&mut self, threads: &Path) -> Option<u64> {
        let now = read(threads);
        let was = self.last.replace(now.clone())?;
        let rises: Vec<u64> = (now.iter())
            .filter_map(|(id, now)| Some(now.saturating_sub(*was.get(id)?)))
            .collect();
        (!rises.is_empty()).then(|| rises.iter().sum::<u64>() / 1_000_000)
    }
}

/// The wait of each vCPU thread under `threads`. One that ended as it was read is left out.
fn read(threads: &Path) -> HashMap<String, u64> {
    let entries = std::fs::read_dir(threads).into_iter().flatten().flatten();
    entries
        .filter_map(|entry| {
            let of = |file: &str| std::fs::read_to_string(entry.path().join(file)).ok();
            if !is_vcpu(of("comm")?.trim_end()) {
                return None;
            }
            let wait = of("schedstat")?.split_whitespace().nth(1)?.parse().ok()?;
            Some((entry.file_name().to_string_lossy().into_owned(), wait))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The rise is the vCPU threads' alone, between two reads, and leaves out a thread that one of
    /// the two didn't find
    #[test]
    fn the_guest_s_cpus_waits_are_summed_between_two_reads() {
        let root = std::env::temp_dir().join(format!("rvg-vcpu-waits-{}", std::process::id()));
        let put = |id: u32, name: &str, wait_ms: u64| {
            let at = root.join(id.to_string());
            std::fs::create_dir_all(&at).unwrap();
            std::fs::write(at.join("comm"), format!("{name}\n")).unwrap();
            let times = format!("7000000000 {}\n", wait_ms * 1_000_000);
            std::fs::write(at.join("schedstat"), times.replace('\n', " 12\n")).unwrap();
        };
        let mut waits = Waits { last: None };
        assert_eq!(waits.rise(&root), None, "no threads");
        put(1, "qemu-system-aar", 100);
        assert_eq!(waits.rise(&root), None, "none of the guest's");
        put(2, "CPU 0/KVM", 50);
        put(3, "CPU 1/RS", 60);
        assert_eq!(waits.rise(&root), None, "the first read of them");
        put(1, "qemu-system-aar", 9_000);
        put(2, "CPU 0/KVM", 75);
        put(3, "CPU 1/RS", 1_060);
        assert_eq!(waits.rise(&root), Some(1_025));
        assert_eq!(waits.rise(&root), Some(0), "no wait since");
        put(2, "CPU 0/KVM", 80);
        put(4, "CPU 2/KVM", 5_000);
        std::fs::remove_dir_all(root.join("3")).unwrap();
        assert_eq!(waits.rise(&root), Some(5), "one new and one gone");
        std::fs::remove_dir_all(&root).unwrap();
        assert_eq!(waits.rise(&root), None, "all gone");
    }
}
