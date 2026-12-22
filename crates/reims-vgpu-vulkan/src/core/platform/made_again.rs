//! What a guest already holds of an object made again as its suspended VM comes back: the numbers
//! the platform picked for the object where it was first made, which its creator takes no argument
//! for. A replay names them around the create ([`with`]), and the platform's create, on the same
//! thread, gives the object the number named rather than its next one
//! ([`take_sampler_index`], [`take_unique_identifier`]). Outside a replay both answer `None`.

use std::cell::Cell;

/// A number the next object of its kind made on the thread is given.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Number {
    /// A sampler state's resource index, which the guest's argument buffers hold: one
    /// [`GpuDevice::hold_sampler_indices`](super::device::GpuDevice::hold_sampler_indices) holds.
    SamplerIndex(u32),
    /// A pipeline state's `uniqueIdentifier`, which the guest read.
    UniqueIdentifier(u64),
}

thread_local! {
    static NUMBER: Cell<Option<Number>> = const { Cell::new(None) };
}

/// Runs `make`, whose first create of `number`'s kind on this thread gives its object `number`;
/// with `None`, `make` alone. No number is left for a create after it, however it ends.
pub fn with<T>(number: Option<Number>, make: impl FnOnce() -> T) -> T {
    /// Takes the number back, on an unwind too.
    struct Cleared;
    impl Drop for Cleared {
        fn drop(&mut self) {
            NUMBER.set(None);
        }
    }
    NUMBER.set(number);
    let _cleared = Cleared;
    make()
}

/// The resource index the sampler state being made on this thread is to have, once.
pub fn take_sampler_index() -> Option<u32> {
    let Some(Number::SamplerIndex(index)) = NUMBER.get() else {
        return None;
    };
    NUMBER.set(None);
    Some(index)
}

/// The `uniqueIdentifier` the pipeline state being made on this thread is to have, once.
pub fn take_unique_identifier() -> Option<u64> {
    let Some(Number::UniqueIdentifier(id)) = NUMBER.get() else {
        return None;
    };
    NUMBER.set(None);
    Some(id)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A number goes to the first create of its kind inside the call alone
    #[test]
    fn a_number_is_taken_once_by_its_kind() {
        let taken = with(Some(Number::SamplerIndex(7)), || {
            let other = take_unique_identifier();
            (other, take_sampler_index(), take_sampler_index())
        });
        assert_eq!(taken, (None, Some(7), None));
        with(Some(Number::UniqueIdentifier(9)), || ());
        assert_eq!(take_unique_identifier(), None);
    }
}
