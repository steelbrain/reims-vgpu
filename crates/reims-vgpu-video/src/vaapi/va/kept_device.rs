//! On Windows, each DXGI adapter's Direct3D 12 device kept from the process's first VA display on
//! the adapter until its exit ([`keep`]), so that no display after the first has the video driver
//! start again.
//!
//! Direct3D 12 makes one device a process and adapter, which lives while anything holds it. Where
//! a display that decoded nothing ends, nothing does, and the next display's open makes another.
//! **Measured** on a UHD Graphics 630 (driver 31.0.101.2145, 2026-12-27): as the device goes,
//! Windows unloads four libraries of Intel's driver (`igd12umd64.dll`, `igd12um64kbl.dll`,
//! `igdgmm64.dll`, `igdinfo64.dll`) and leaves its video half and its compiler loaded
//! (`igd12dxva64.dll`, `igc64.dll`). With the device kept nothing is unloaded, the next display
//! gets the same device, and the process holds 36 KiB of the adapter's memory with no display
//! open. A VM keeps its one display for as long as it runs, so for a VM this keeps
//! nothing more.
//!
//! **It did not stop the crash it was made for** (docs/video/bugs.md, U46): a process that opened
//! one device of ours after another ended now and then in an access violation in
//! `igd12dxva64.dll`. **Measured** there: 1 of 10 rounds of the C API's harness tests with the
//! device kept, 3 of 20 without. The crash went with the trial of the driver's H.264 encoder in
//! the same process, which now runs in one of its own.
//!
//! The vendor does not decide: every adapter's device is kept.
//!
//! **A device that was removed** (`GetDeviceRemovedReason`) is let go of at the next open,
//! whichever adapter that is on, and the adapter's is made anew. Direct3D 12 answers the removed
//! device while anything else still holds it. That one is not kept, and the open goes on to what
//! the VA driver says of it.

use super::display::Luid;

/// The devices kept, each by the adapter it was asked for on. The default adapter's (`None`) is
/// another entry than its LUID's, for the same device.
struct Kept<D>(Vec<(Option<Luid>, D)>);

impl<D> Kept<D> {
    /// Lets go of each device that is `removed`, then keeps the one `make` answers for `adapter`
    /// where none is kept; `Err` with why where none could be.
    fn keep(
        &mut self,
        adapter: Option<Luid>,
        removed: impl Fn(&D) -> bool,
        make: impl FnOnce() -> Result<D, String>,
    ) -> Result<(), String> {
        self.0.retain(|(_, device)| !removed(device));
        if self.0.iter().any(|(at, _)| *at == adapter) {
            return Ok(());
        }
        let device = make()?;
        if removed(&device) {
            return Err("it was removed, and something still holds it".to_owned());
        }
        self.0.push((adapter, device));
        Ok(())
    }
}

/// Keeps the Direct3D 12 device of `adapter` (`None`: the default one) until the process exits,
/// where none that works is kept yet. Asked before the VA driver makes the device; two threads
/// that ask at once keep one. Where none can be kept the log says why, and the open goes on.
#[cfg(windows)]
pub(super) fn keep(adapter: Option<Luid>) {
    use super::d3d12::{self, Com};
    use super::removed::{Kind, removed_reason};
    use crate::core::sync::Mutex;

    static KEPT: Mutex<Kept<Com>> = Mutex::new(Kept(Vec::new()));

    // SAFETY: each device here is an `ID3D12Device`, which its `Com` keeps alive.
    let removed = |device: &Com| unsafe { removed_reason(Kind::D3d12, device.raw()) } != 0;
    let kept = (KEPT.lock()).keep(adapter, removed, || d3d12::device_on(adapter));
    if let Err(why) = kept {
        log::info!("hardware video: the adapter's Direct3D 12 device is not kept: {why}");
    }
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use super::*;

    /// An adapter's device is made once, whatever displays open on it, and another adapter's is
    /// its own.
    #[test]
    fn an_adapters_device_is_made_once() {
        let mut kept = Kept(Vec::new());
        let made = Cell::new(0);
        let make = || {
            made.set(made.get() + 1);
            Ok(made.get())
        };
        for adapter in [Some([1; 8]), Some([1; 8]), Some([2; 8]), Some([1; 8])] {
            kept.keep(adapter, |_| false, make).unwrap();
        }
        assert_eq!(kept.0, [(Some([1; 8]), 1), (Some([2; 8]), 2)]);
    }

    /// A device that was removed is let go of at the next open, on whichever adapter, before
    /// another is made: Direct3D 12 answers the removed one while it is held.
    #[test]
    fn a_removed_device_is_let_go_of_before_another_is_made() {
        use std::rc::Rc;

        let mut kept = Kept(Vec::new());
        let lost = Rc::new("lost");
        let removed = |device: &Rc<&str>| **device == "lost";
        for adapter in [None, Some([1; 8])] {
            kept.keep(adapter, |_| false, || Ok(Rc::clone(&lost)))
                .unwrap();
        }
        let make = || {
            assert_eq!(Rc::strong_count(&lost), 1, "the removed device is held");
            Ok(Rc::new("new"))
        };
        kept.keep(Some([1; 8]), removed, make).unwrap();
        assert_eq!(kept.0, [(Some([1; 8]), Rc::new("new"))]);
    }

    /// A removed device that Direct3D 12 answers again is not kept, and the next open asks anew.
    #[test]
    fn a_removed_device_is_never_kept() {
        let mut kept = Kept(Vec::new());
        let removed = |device: &&str| *device == "lost";
        assert!(kept.keep(None, removed, || Ok("lost")).is_err());
        assert!(kept.0.is_empty());
        kept.keep(None, removed, || Ok("new")).unwrap();
        assert_eq!(kept.0, [(None, "new")]);
    }

    /// The adapter's device outlives the display that opened it: once the display's end is made,
    /// the device `D3D12CreateDevice` answers is one the process already holds. Passes with a
    /// note where the host opens no VA display. Not shown yet: that it fails where the device is
    /// not kept.
    #[cfg(windows)]
    #[test]
    fn an_adapters_device_outlives_its_display() {
        use super::super::d3d12::default_adapter_device_references;
        use super::super::display::Display;
        use crate::core::runtime::StdRuntime;
        use crate::driver_order::{Owner, PROCESS};

        let display = match Display::open_adapter(None, StdRuntime::shared()) {
            Ok(display) => display,
            Err(why) => {
                eprintln!("not run: this host opens no VA display: {why}");
                return;
            }
        };
        drop(display);
        // A context's making waits for the other displays' ends.
        let ended = PROCESS.turn_to_make(&StdRuntime, Owner::display(), "a test's look");
        drop(ended.expect("the display's end"));
        assert_eq!(default_adapter_device_references(), 1);
    }
}
