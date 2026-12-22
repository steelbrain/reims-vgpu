//! The bytes of a snapshot on their way to the host and back ([`Writer`], [`Reader`]).
//!
//! A snapshot holds the guest's GPU memory, gigabytes of it, so it is written and read piece by
//! piece through the host's functions and never whole in memory of this process. Memory goes in
//! chunks of [`CHUNK`], each behind a byte that says whether it is all zeros, which are not
//! written: a guest's pool and heaps hold many. A load writes such a chunk's zeros, as the memory
//! of a block taken again is undefined.

use crate::error::Error;
use crate::refused::Refused;

/// Takes the next bytes of a snapshot: false where it takes no more (a full disk), which ends the
/// save.
pub type SnapshotWrite<'a> = &'a mut dyn FnMut(&[u8]) -> bool;

/// Fills its bytes with a snapshot's next ones: false where it has no such many more, which ends
/// the load.
pub type SnapshotRead<'a> = &'a mut dyn FnMut(&mut [u8]) -> bool;

/// The length of a chunk of memory, but for a range's last one: 1 MiB.
pub(crate) const CHUNK: usize = 1 << 20;

/// The byte ahead of a chunk that is all zeros, whose bytes do not follow.
const ZEROS: u8 = 0;

/// The byte ahead of a chunk whose bytes follow.
const BYTES: u8 = 1;

/// The longest header a load reads: a snapshot's records with the guest's GPU libraries, which are
/// no memory of the guest's.
const HEADER_MAX: u64 = 1 << 30;

/// Writes a snapshot.
pub(crate) struct Writer<'a> {
    to: SnapshotWrite<'a>,
    /// The bytes written.
    pub(crate) written: u64,
}

impl<'a> Writer<'a> {
    pub(crate) fn new(to: SnapshotWrite<'a>) -> Self {
        Writer { to, written: 0 }
    }

    /// Writes `bytes` as they are.
    pub(crate) fn raw(&mut self, bytes: &[u8]) -> Result<(), Refused> {
        if !(self.to)(bytes) {
            return Err(Refused::save(
                Error::HostResources,
                "the save's file took no more bytes".to_owned(),
            ));
        }
        self.written = self.written.saturating_add(bytes.len() as u64);
        Ok(())
    }

    /// Writes `header` behind its length: refused where it is longer than a load reads.
    pub(crate) fn header(&mut self, header: &[u8]) -> Result<(), Refused> {
        if header.len() as u64 > HEADER_MAX {
            return Err(Refused::save(
                Error::HostResources,
                "the VM's apps hold more GPU programs than a suspended VM can hold".to_owned(),
            ));
        }
        self.raw(&(header.len() as u64).to_le_bytes())?;
        self.raw(header)
    }

    /// Writes the range of memory `bytes`, its chunks of zeros by their mark alone.
    pub(crate) fn memory(&mut self, bytes: &[u8]) -> Result<(), Refused> {
        for chunk in bytes.chunks(CHUNK) {
            if is_zero(chunk) {
                self.raw(&[ZEROS])?;
            } else {
                self.raw(&[BYTES])?;
                self.raw(chunk)?;
            }
        }
        Ok(())
    }
}

/// Reads a snapshot a [`Writer`] wrote, by the same calls in the same order.
pub(crate) struct Reader<'a> {
    from: SnapshotRead<'a>,
}

impl<'a> Reader<'a> {
    pub(crate) fn new(from: SnapshotRead<'a>) -> Self {
        Reader { from }
    }

    /// Fills `into`.
    pub(crate) fn raw(&mut self, into: &mut [u8]) -> Result<(), Refused> {
        if (self.from)(into) {
            Ok(())
        } else {
            Err(damaged())
        }
    }

    /// The bytes of [`Writer::header`]. A length no header has is refused before its bytes are
    /// read, and the room for them grows as they come.
    pub(crate) fn header(&mut self) -> Result<Vec<u8>, Refused> {
        let mut length = [0; 8];
        self.raw(&mut length)?;
        let length = u64::from_le_bytes(length);
        let mut left = (usize::try_from(length).ok())
            .filter(|_| length <= HEADER_MAX)
            .ok_or_else(damaged)?;
        let mut header = Vec::new();
        while left > 0 {
            let at = header.len();
            let next = left.min(CHUNK);
            header.resize(at + next, 0);
            self.raw(&mut header[at..])?;
            left -= next;
        }
        Ok(header)
    }

    /// Fills the range of memory `into`, as long as the one [`Writer::memory`] was given.
    pub(crate) fn memory(&mut self, into: &mut [u8]) -> Result<(), Refused> {
        for chunk in into.chunks_mut(CHUNK) {
            let mut mark = [0; 1];
            self.raw(&mut mark)?;
            match mark[0] {
                ZEROS => chunk.fill(0),
                BYTES => self.raw(chunk)?,
                _ => return Err(damaged()),
            }
        }
        Ok(())
    }
}

/// The refusal of bytes that are no snapshot of this build, or end early.
pub(crate) fn damaged() -> Refused {
    Refused::load(
        Error::InvalidArgument,
        "the save is damaged, or another version of reims-vgpu made it".to_owned(),
    )
}

/// Whether every byte of `bytes` is 0.
fn is_zero(bytes: &[u8]) -> bool {
    // Words first, which the compiler reads many of at once; a chunk with bytes mostly says so in
    // its first page.
    // SAFETY: any bytes are a valid `u128`.
    let (head, words, tail) = unsafe { bytes.align_to::<u128>() };
    (head.iter().chain(tail)).all(|&byte| byte == 0)
        && (words.chunks(256)).all(|page| page.iter().fold(0, |or, &word| or | word) == 0)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What `write` writes.
    fn written(write: impl FnOnce(&mut Writer<'_>)) -> Vec<u8> {
        let mut out = Vec::new();
        write(&mut Writer::new(&mut |bytes| {
            out.extend_from_slice(bytes);
            true
        }));
        out
    }

    /// Runs `read` on `bytes`; answers what it left of them.
    fn reading<T>(bytes: &[u8], read: impl FnOnce(&mut Reader<'_>) -> T) -> (T, usize) {
        let mut left = bytes;
        let answer = read(&mut Reader::new(&mut |into: &mut [u8]| {
            let Some((next, rest)) = left.split_at_checked(into.len()) else {
                return false;
            };
            into.copy_from_slice(next);
            left = rest;
            true
        }));
        (answer, left.len())
    }

    /// Memory comes back as it was, into memory that held other bytes: a chunk of zeros, which is
    /// written as its mark alone, chunks whose only byte is their first or last, and a last one
    /// shorter than the rest
    #[test]
    fn memory_comes_back_and_its_zeros_are_not_written() {
        let mut memory = vec![0u8; 4 * CHUNK + 777];
        memory[CHUNK] = 1;
        memory[3 * CHUNK - 1] = 2;
        memory[4 * CHUNK + 776] = 3;
        let out = written(|w| {
            w.memory(&memory).unwrap();
            assert_eq!(w.written, 5 + 2 * CHUNK as u64 + 777);
        });
        assert_eq!(out.len(), 5 + 2 * CHUNK + 777);
        let mut back = vec![0xffu8; memory.len()];
        assert_eq!(reading(&out, |r| r.memory(&mut back)), (Ok(()), 0));
        assert!(back == memory);
    }

    /// Bytes that end early, a mark that is none and a header of no header's length are each
    /// refused as damaged, the last before its bytes are asked for
    #[test]
    fn damaged_bytes_are_refused() {
        let kind = |answer: Result<(), Refused>| answer.map_err(|refused| refused.error());
        let out = written(|w| w.memory(&[5; 100]).unwrap());
        let mut back = [0u8; 100];
        let (answer, _) = reading(&out[..100], |r| r.memory(&mut back));
        assert_eq!(kind(answer), Err(Error::InvalidArgument));
        let (answer, _) = reading(&[2; 101], |r| r.memory(&mut back));
        assert_eq!(kind(answer), Err(Error::InvalidArgument));
        let (answer, left) = reading(&[0xff; 64], |r| r.header().map(drop));
        assert_eq!((kind(answer), left), (Err(Error::InvalidArgument), 56));
        let out = written(|w| w.header(b"a header").unwrap());
        assert_eq!(
            reading(&out, |r| r.header().unwrap()),
            (b"a header".to_vec(), 0)
        );
    }

    /// A write the host refuses ends the save, saying so
    #[test]
    fn a_write_the_host_refuses_is_refused() {
        let mut room = 2;
        let mut to = |_: &[u8]| {
            room -= 1;
            room > 0
        };
        let refused = Writer::new(&mut to).header(b"a header").unwrap_err();
        assert_eq!(refused.why(), "the save's file took no more bytes");
    }
}
