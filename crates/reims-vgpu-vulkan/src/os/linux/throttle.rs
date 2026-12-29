//! How long the host's CPU was throttled for heat, as Linux counts it for Intel's, for the minute's
//! line of late frames (reims-vgpu's `graphics::late_frames`): a picture that is smooth at first and
//! worse with time may be a CPU that got hot.
//!
//! The counter is the kernel's `thermal_throttle` (`drivers/thermal/intel/therm_throt.c`), which
//! anyone may read, in milliseconds since the boot. Read as CPU 0 has it, of its package: on a host
//! with several sockets only the package of CPU 0 counts. The kernel adds a spell of throttling as
//! the spell ends, on each CPU that takes the package's interrupt, or, where it directs that to one
//! CPU, there alone, by default the package's first. So one longer than a minute is in the minute it
//! ends in, whole, and none is told of a host whose user directed the interrupt to another CPU.
//! Power limits are not in it.
//!
//! Without the file (another maker's CPU, another architecture, a kernel without the driver) nothing
//! is said, as for a counter that does not read as a number or went back.

use std::path::Path;

use crate::core::sync::Mutex;

/// The counter's file.
const COUNTER: &str =
    "/sys/devices/system/cpu/cpu0/thermal_throttle/package_throttle_total_time_ms";

/// The counter's last read.
static THROTTLED: Mutex<Throttled> = Mutex::new(Throttled { last: None });

/// How many milliseconds of throttling for heat the counter took in since the call before; 0 where
/// it took in none, at the first call, and where the counter says nothing (the module's docs). One
/// read of a file of the kernel's.
pub fn throttled_for_heat_ms() -> u64 {
    THROTTLED.lock().rise(Path::new(COUNTER))
}

/// The counter as last read; `None` where that read gave no number.
struct Throttled {
    last: Option<u64>,
}

impl Throttled {
    /// The counter's rise in `file` since the last read, 0 where one of the two gave no number or it
    /// went back; the next rise is from this read.
    fn rise(&mut self, file: &Path) -> u64 {
        let now = std::fs::read_to_string(file)
            .ok()
            .and_then(|text| text.trim().parse::<u64>().ok());
        let was = std::mem::replace(&mut self.last, now);
        (now.zip(was)).map_or(0, |(now, was)| now.saturating_sub(was))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The rise is between two reads that gave numbers: none at the first, where the counter stood
    /// or went back, where its file is missing or holds no number, nor at the read after one of those
    #[test]
    fn a_rise_is_between_two_numbers() {
        let file = std::env::temp_dir().join(format!("rvg-throttle-{}", std::process::id()));
        let mut throttled = Throttled { last: None };
        let mut at = |text: Option<&str>| {
            match text {
                Some(text) => std::fs::write(&file, text).unwrap(),
                None => std::fs::remove_file(&file).unwrap(),
            }
            throttled.rise(&file)
        };
        let reads = [
            (Some("1200\n"), 0),
            (Some("13500\n"), 12_300),
            (Some("13500\n"), 0),
            (Some("400\n"), 0),
            (Some("650\n"), 250),
            (None, 0),
            (Some("9000\n"), 0),
            (Some("9001\n"), 1),
            (Some("hot\n"), 0),
            (Some("-5\n"), 0),
            (Some(""), 0),
            (Some("9100\n"), 0),
            (Some("9200\n"), 100),
        ];
        for (i, (text, rise)) in reads.into_iter().enumerate() {
            assert_eq!(at(text), rise, "read {i}, {text:?}");
        }
        std::fs::remove_file(&file).unwrap();
    }
}
