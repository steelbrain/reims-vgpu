//! Who holds the process's rt device, by where each handle of it was taken and on which thread:
//! what the let-go of the device says where one outlives its wait
//! ([`super::RtPlatform::let_go_of_device`]). Counted in a build with debug assertions, as the
//! tests' is. A release build says how many there are and no more, since each buffer, texture and
//! command buffer takes one.

/// A handle's place in the count, which it leaves as this drops.
#[derive(Default)]
pub(super) struct Holder {
    #[cfg(debug_assertions)]
    counted: Option<counted::Entry>,
}

impl Holder {
    /// The place of another handle of `object`, taken by the caller: none where the object is no
    /// rt device.
    #[cfg_attr(debug_assertions, track_caller)]
    pub(super) fn of<T: 'static>(object: &std::sync::Arc<T>) -> Self {
        #[cfg(debug_assertions)]
        return Self {
            counted: counted::enter(object),
        };
        #[cfg(not(debug_assertions))]
        {
            let _ = object;
            Self::default()
        }
    }
}

#[cfg(debug_assertions)]
impl Drop for Holder {
    fn drop(&mut self) {
        if let Some(entry) = &self.counted {
            counted::leave(entry);
        }
    }
}

/// Where the handles of `device` that live were taken, but for the platform's own, in parentheses
/// behind a space: ` (2 at command.rs:1153 on reims-vgpu.lane)`. Empty where none is counted.
pub(super) fn named(device: &super::RtDevice) -> String {
    #[cfg(debug_assertions)]
    return counted::named(device);
    #[cfg(not(debug_assertions))]
    {
        let _ = device;
        String::new()
    }
}

#[cfg(debug_assertions)]
mod counted {
    use std::any::TypeId;
    use std::collections::BTreeMap;
    use std::panic::Location;
    use std::sync::Arc;

    use crate::core::sync::Mutex;
    use crate::rt_platform::RtDevice;

    /// A device's address, where a handle of it was taken, and the thread that took it.
    pub(super) type Entry = (usize, &'static Location<'static>, String);

    /// How many handles live of each entry.
    static HELD: Mutex<BTreeMap<Entry, usize>> = Mutex::new(BTreeMap::new());

    #[track_caller]
    pub(super) fn enter<T: 'static>(object: &Arc<T>) -> Option<Entry> {
        if TypeId::of::<T>() != TypeId::of::<RtDevice>() {
            return None;
        }
        let thread = std::thread::current();
        let thread = thread.name().unwrap_or("a thread with no name").to_owned();
        let entry = (Arc::as_ptr(object).addr(), Location::caller(), thread);
        *HELD.lock().entry(entry.clone()).or_default() += 1;
        Some(entry)
    }

    pub(super) fn leave(entry: &Entry) {
        let mut held = HELD.lock();
        if let Some(count) = held.get_mut(entry) {
            *count -= 1;
            if *count == 0 {
                held.remove(entry);
            }
        }
    }

    pub(super) fn named(device: &RtDevice) -> String {
        let at = std::ptr::from_ref(device).addr();
        let named: Vec<String> = (HELD.lock().iter())
            .filter(|((of, ..), _)| *of == at)
            .map(|((_, taken, thread), count)| format!("{count} at {taken} on {thread}"))
            .collect();
        if named.is_empty() {
            return named.concat();
        }
        format!(" ({})", named.join(", "))
    }
}
