//! What a guest already holds of an object made again as its suspended VM comes back: the numbers
//! the platform picked for the object where it was first made, which its creator takes no argument
//! for. A replay names them around the create ([`with`]), and the platform's create, on the same
//! thread, gives the object the number named rather than its next one
//! ([`take_sampler_index`], [`take_unique_identifier`], [`take_import`]). Outside a replay each
//! answers `None`. An object the host gives a block of its own is made in it the same way, in a
//! replay or not ([`take_place`]).

use std::cell::Cell;

/// A number the next object of its kind made on the thread is given.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Number {
    /// A sampler state's resource index, which the guest's argument buffers hold: one
    /// [`GpuDevice::hold_sampler_indices`](super::device::GpuDevice::hold_sampler_indices) holds.
    SamplerIndex(u32),
    /// A pipeline state's `uniqueIdentifier`, which the guest read.
    UniqueIdentifier(u64),
    /// Where the memory of a no-copy object lay in the GPU's addresses, some of which the guest
    /// holds.
    Import(ImportCapture),
    /// Whether the GPU may have written the copy of a `Managed` buffer it keeps, as
    /// [`Buffer::gpu_wrote`](super::resource::Buffer::gpu_wrote) answered.
    GpuWrote(bool),
    /// The GPU address of the block the host took for the object's memory
    /// ([`GpuDevice::indirect_command_buffer_length`](super::device::GpuDevice::indirect_command_buffer_length)):
    /// not only in a replay.
    Place(u64),
}

/// What takes the memory a platform made for the host pages of a no-copy buffer or heap, its
/// import of them or its copy, at its GPU address again in another process of the same build, on
/// the same GPU and driver: [`Buffer::import_capture`](super::resource::Buffer::import_capture)'s
/// answer, which a replay gives back as a [`Number::Import`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ImportCapture {
    /// Whether it is an import of the pages; else a copy of them, in memory of the platform's own.
    pub imported: bool,
    /// The whole allocation's bytes.
    pub alloc_len: u64,
    /// The memory's offset in it.
    pub offset: u64,
    /// The memory's bytes.
    pub len: u64,
    /// Its first byte's GPU address.
    pub gpu_address: u64,
    /// The driver's own number of the buffer at the address.
    pub opaque_buffer_address: u64,
    /// The driver's own number of the allocation.
    pub opaque_memory_address: u64,
}

impl ImportCapture {
    /// Whether the `length` bytes at GPU address `at` lie in the memory.
    #[must_use]
    pub fn holds(&self, at: u64, length: u64) -> bool {
        at.checked_sub(self.gpu_address)
            .and_then(|first| first.checked_add(length))
            .is_some_and(|end| end <= self.len)
    }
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

/// Where the memory of the no-copy object being made on this thread is to lie, once.
pub fn take_import() -> Option<ImportCapture> {
    let capture = import_asked()?;
    NUMBER.set(None);
    Some(capture)
}

/// What the next [`take_import`] on this thread takes, left for it.
pub fn import_asked() -> Option<ImportCapture> {
    match NUMBER.get() {
        Some(Number::Import(capture)) => Some(capture),
        _ => None,
    }
}

/// Whether the GPU may have written its copy of the `Managed` buffer being made again on this
/// thread, once: such a copy keeps the bytes its block has, which a load gives it.
pub fn take_gpu_wrote() -> Option<bool> {
    let Some(Number::GpuWrote(wrote)) = NUMBER.get() else {
        return None;
    };
    NUMBER.set(None);
    Some(wrote)
}

/// The GPU address of the block the object being made on this thread is to lie in, once.
pub fn take_place() -> Option<u64> {
    let Some(Number::Place(at)) = NUMBER.get() else {
        return None;
    };
    NUMBER.set(None);
    Some(at)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A capture holds a range from its first byte to its last, and none past either end
    #[test]
    fn a_capture_holds_what_lies_in_its_memory() {
        let capture = ImportCapture {
            imported: true,
            alloc_len: 0x3000,
            offset: 0,
            len: 0x2000,
            gpu_address: 0x1_0000,
            opaque_buffer_address: 1,
            opaque_memory_address: 2,
        };
        assert!(capture.holds(0x1_0000, 0x2000));
        assert!(capture.holds(0x1_1000, 0x1000));
        assert!(!capture.holds(0x1_1000, 0x1001));
        assert!(!capture.holds(0xffff, 1));
        assert!(!capture.holds(u64::MAX, 2));
        let taken = with(Some(Number::Import(capture)), || {
            (take_sampler_index(), take_import(), take_import())
        });
        assert_eq!(taken, (None, Some(capture), None));
    }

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
