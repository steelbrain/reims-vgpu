//! What the driver says of the process's memory: each of its heaps' budget, the bytes the process
//! may hold there now, and usage, the bytes it holds (`VK_EXT_memory_budget`). The system moves a
//! budget as other programs take and give back the GPU's memory. A process past one may have its
//! memory moved out of the GPU's own, or an allocation or a submission fail, and none of rt's
//! gauges show it: they count what rt holds, not what the driver and the system make of it. On
//! Windows the system does this itself; elsewhere a driver may answer a budget that is never
//! passed.
//!
//! The heaps are looked at as the device opens and then at each look of the gauges' thread, every
//! 5 s (`super::gauge_log`): one query of the physical device, which waits for no work. What the
//! looks saw is kept, so a lost device's lines and the diagnostic lines (`super::diag::write`)
//! ask the driver nothing: they give the last look, with its age, the most used and the least
//! budget of any look, and how many looks saw a heap past its budget and by how much at most. The
//! first look past a budget writes a line, and each counts ([`PAST_BUDGET_CODE`]). A physical
//! device that does not list the extension is not looked at. A diagnostic: nothing rt or the
//! guest does follows from it.
//!
//! The looks are of the process's latest device, until its [`Watch`] drops, which waits for a look
//! in progress: no query runs beside the instance's end. Each look of the gauges' thread is a step
//! of the exit gate's ([`look`]), so none runs beside the exit's destructors either, where the
//! process exits with the device live.

use ash::vk;
use metal2vulkan_runtime as rt;

use crate::core::sync::Mutex;
use crate::exit_gate::Step;

/// The log target of the line.
const TARGET: &str = "reims_vgpu_vulkan::rt_platform";

/// The code of a look that saw the process hold more in a heap than its budget, counted by the
/// look.
pub const PAST_BUDGET_CODE: &str = "rt-memory-past-budget";

/// A heap as one look saw it, in bytes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Heap {
    /// Its size.
    size: u64,
    /// Whether it is the device's own memory.
    local: bool,
    /// What the process may hold in it.
    budget: u64,
    /// What the process holds in it.
    used: u64,
}

/// What the looks at a device's heaps saw.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct Seen {
    /// The last look's time on rt's host clock.
    at: u64,
    /// The heaps as the last look saw them.
    heaps: Vec<Heap>,
    /// The most used and the least budget of each heap, of every look.
    most: Vec<(u64, u64)>,
    /// How many looks there were.
    looks: u64,
    /// How many of them saw a heap past its budget.
    past: u64,
    /// The most bytes a look saw a heap past its budget.
    past_most: u64,
}

impl Seen {
    /// Adds a look at `at` that saw `heaps`: the bytes the heap furthest past its budget is past
    /// it, 0 where none is.
    fn look(&mut self, at: u64, heaps: Vec<Heap>) -> u64 {
        self.most.resize(heaps.len(), (0, u64::MAX));
        for (heap, (used, budget)) in heaps.iter().zip(&mut self.most) {
            *used = heap.used.max(*used);
            *budget = heap.budget.min(*budget);
        }
        let past = (heaps.iter())
            .map(|heap| heap.used.saturating_sub(heap.budget))
            .max()
            .unwrap_or(0);
        (self.at, self.heaps) = (at, heaps);
        self.looks += 1;
        self.past += u64::from(past != 0);
        self.past_most = self.past_most.max(past);
        past
    }

    /// What was seen, as a line says it at `now` on rt's host clock.
    fn text(&self, now: u64) -> String {
        let mib = |bytes: u64| bytes >> 20;
        let heaps: Vec<String> = (self.heaps.iter().zip(&self.most).enumerate())
            .map(|(n, (heap, (used, budget)))| {
                format!(
                    "heap {n}{} of {} MiB: {} MiB used of a budget of {} MiB (at most {} MiB \
                     used, the least budget {} MiB)",
                    if heap.local {
                        ", the device's own,"
                    } else {
                        ""
                    },
                    mib(heap.size),
                    mib(heap.used),
                    mib(heap.budget),
                    mib(*used),
                    mib(*budget)
                )
            })
            .collect();
        format!(
            "the driver's account of the process's memory, {:.3} s before: {}; past a budget at \
             {} of {} looks, by {} MiB at most",
            now.saturating_sub(self.at) as f64 / 1e9,
            heaps.join("; "),
            self.past,
            self.looks,
            mib(self.past_most)
        )
    }
}

/// The device looked at, and what the looks saw.
struct Looked {
    /// Its watch's number.
    watch: u64,
    /// The instance the physical device is of, alive while it is looked at.
    instance: rt::Instance,
    physical: vk::PhysicalDevice,
    seen: Seen,
}

/// The process's latest device, held for each look and each line.
static LOOKED: Mutex<(u64, Option<Looked>)> = Mutex::new((0, None));

/// Keeps a device looked at: its drop, with the device's, ends the looks.
pub(super) struct Watch(u64);

impl Drop for Watch {
    fn drop(&mut self) {
        let gone = {
            let mut looked = LOOKED.lock();
            (looked.1).take_if(|device| device.watch == self.0)
        };
        // The instance's handle, let go of with the lock let go of.
        drop(gone);
    }
}

/// Looks at the heaps of `physical`, a device of `instance`'s, from now on, in place of the
/// device before it, and looks at them once: `None` where the device does not list
/// `VK_EXT_memory_budget`.
///
/// # Safety
///
/// `physical` is a physical device `instance` lists.
pub(super) unsafe fn watch(instance: &rt::Instance, physical: vk::PhysicalDevice) -> Option<Watch> {
    let (_, raw) = instance.raw();
    // SAFETY: the caller's; the instance is alive.
    let listed = unsafe { raw.enumerate_device_extension_properties(physical) };
    let budgets = (listed.unwrap_or_default().iter())
        .any(|p| p.extension_name_as_c_str() == Ok(ash::ext::memory_budget::NAME));
    if !budgets {
        return None;
    }
    let (watch, before) = {
        let mut looked = LOOKED.lock();
        looked.0 += 1;
        let watch = looked.0;
        let device = Looked {
            watch,
            instance: instance.clone(),
            physical,
            seen: Seen::default(),
        };
        (watch, looked.1.replace(device))
    };
    drop(before);
    look_now();
    Some(Watch(watch))
}

/// The heaps of `physical` as the driver answers them now.
///
/// # Safety
///
/// `physical` is a live `instance`'s, and lists `VK_EXT_memory_budget`.
unsafe fn heaps_of(instance: &ash::Instance, physical: vk::PhysicalDevice) -> Vec<Heap> {
    let mut budget = vk::PhysicalDeviceMemoryBudgetPropertiesEXT::default();
    let mut memory = vk::PhysicalDeviceMemoryProperties2::default().push_next(&mut budget);
    // SAFETY: the caller's; the one structure chained is of an extension the device lists.
    unsafe { instance.get_physical_device_memory_properties2(physical, &mut memory) };
    let memory = memory.memory_properties;
    (memory.memory_heaps_as_slice().iter())
        .zip(budget.heap_budget.into_iter().zip(budget.heap_usage))
        .map(|(heap, (budget, used))| Heap {
            size: heap.size,
            local: heap.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL),
            budget,
            used,
        })
        .collect()
}

/// A look at the latest device's heaps, where one is watched: a call of the driver on a thread of the
/// library's own, in a step of the exit gate's.
pub(super) fn look(_: &Step) {
    look_now();
}

/// [`look`], on a thread that makes a device or in a step. Called where a driver may run.
fn look_now() {
    let past = {
        let mut looked = LOOKED.lock();
        let Some(device) = looked.1.as_mut() else {
            return;
        };
        // SAFETY: the watched device's, of the instance it holds, which lists the extension
        // (`watch`).
        let heaps = unsafe { heaps_of(device.instance.raw().1, device.physical) };
        let now = rt::host_time();
        let past = device.seen.look(now, heaps);
        (past != 0).then(|| device.seen.text(now))
    };
    if let Some(text) = past {
        crate::counted_warn!(
            PAST_BUDGET_CODE, target: TARGET,
            "the process holds more of the GPU's memory than the system lets it now, so the system \
             may move some of it out of the GPU's reach, or refuse more: {text}"
        );
    }
}

/// What the looks at the latest device saw, as a line says it; `None` where none is watched. It
/// asks the driver nothing, and waits at most half a second for a look in progress, as the driver
/// of a GPU that was lost may hold one.
pub(super) fn text() -> Option<String> {
    let looked = LOOKED.try_lock_for(std::time::Duration::from_millis(500))?;
    let device = looked.1.as_ref()?;
    Some(device.seen.text(rt::host_time()))
}

#[cfg(test)]
mod tests {
    use super::*;

    const MIB: u64 = 1 << 20;

    fn heap(size: u64, local: bool, budget: u64, used: u64) -> Heap {
        let (size, budget, used) = (size * MIB, budget * MIB, used * MIB);
        Heap {
            size,
            local,
            budget,
            used,
        }
    }

    /// The line gives each heap as the last look saw it, with that look's age, the most used and
    /// the least budget of any look, and the looks that saw a heap past its budget
    #[test]
    fn the_line_keeps_the_worst_the_looks_saw() {
        let mut seen = Seen::default();
        let shared = heap(16000, false, 15000, 300);
        let look = |budget, used| vec![heap(8176, true, budget, used), shared];
        assert_eq!(seen.look(1_000_000_000, look(7400, 7100)), 0);
        assert_eq!(seen.look(2_000_000_000, look(6000, 7200)), 1200 * MIB);
        assert_eq!(
            seen.look(3_000_000_000, look(7000, 7000)),
            0,
            "at it is not past it"
        );
        assert_eq!(
            seen.text(4_250_000_000),
            "the driver's account of the process's memory, 1.250 s before: heap 0, the device's \
             own, of 8176 MiB: 7000 MiB used of a budget of 7000 MiB (at most 7200 MiB used, the \
             least budget 6000 MiB); heap 1 of 16000 MiB: 300 MiB used of a budget of 15000 MiB \
             (at most 300 MiB used, the least budget 15000 MiB); past a budget at 1 of 3 looks, by \
             1200 MiB at most"
        );
    }

    /// An open device's heaps are looked at from its open on, where its driver lists the
    /// extension, and no longer once it is let go of
    #[test]
    fn an_open_device_is_looked_at_on_vulkan() {
        let platform = super::super::RtPlatform::new();
        let device = (platform.system_default_device()).expect("an rt device on the GPU it holds");
        let raw = device.rt().raw();
        // SAFETY: the instance and physical device are rt's, alive while the device is.
        let lists =
            unsafe { (raw.instance).enumerate_device_extension_properties(raw.physical_device) };
        let lists = (lists.expect("the extensions").iter())
            .any(|p| p.extension_name_as_c_str() == Ok(ash::ext::memory_budget::NAME));
        let said = text();
        println!("{said:?}");
        assert_eq!(said.is_some(), lists);
        assert!(said.is_none_or(|said| said.contains("; past a budget at ")));
        drop(device);
        drop(platform);
        assert_eq!(text(), None, "the looks end with the device");
    }
}
