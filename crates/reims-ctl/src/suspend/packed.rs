//! A suspended VM's state as its file holds it: QEMU's migration stream cut into pieces of
//! [`PIECE`] bytes, each a zstd frame of its own with its checksum, and after them a table of the
//! frames, zstd's seekable format (`contrib/seekable_format` in its sources), which `zstd -d` reads
//! as one stream too. On a suspend every core of the host packs a piece at a time, as the guest
//! stands still and leaves them free, and on a start every core unpacks one, read from its own place
//! in the file. So neither waits for one core, and a disk writes and reads less than half as much.
//!
//! QEMU writes and reads the stream on a Unix socket: it knows nothing of the pieces, and the kept
//! QEMU of an earlier suspend loads a state packed now.
//!
//! One thread of QEMU's carries a stream, and is slower than the cores that pack it. So QEMU gives
//! the guest's memory over several channels beside its first stream where it can (its migration's
//! `multifd`), each a stream in a file of its own. Such a stream is packed and unpacked by the one
//! thread that reads or writes it ([`pack_alone`], [`unpack_alone`]), as there is one for each: none
//! waits for another's, and it holds one piece.
//!
//! A piece that does not match its checksum, and a file that was cut short, are never given to
//! QEMU as they are: what QEMU has by then does not load, and its guest never runs.

use anyhow::{Context, Result, anyhow, bail};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{ErrorKind, Read, Write};
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{Receiver, SyncSender, sync_channel};
use std::sync::{Mutex, PoisonError};
use std::time::Duration;

/// How much of the stream a frame holds.
const PIECE: usize = 1 << 20;

/// zstd's fastest level but for its negative ones. Level 3 took 1.4 times as long for a file 7%
/// smaller (measured on a desktop's 7.7 GiB, 2026-12-23).
const LEVEL: i32 = 1;

/// How often a thread that waits for QEMU on the socket looks whether it is to stop.
pub const LOOK: Duration = Duration::from_millis(200);

/// How much of the file is written before the kernel is asked to begin writing it to the disk: it
/// would wait for a tenth of the RAM otherwise, and the sync at the end wait for the disk.
const WRITE_BACK: u64 = 32 << 20;

/// The table's magic numbers in zstd's seekable format: a skippable frame's, and its last four
/// bytes.
const TABLE: u32 = 0x184D_2A5E;
const TABLE_END: u32 = 0x8F92_EAB1;
/// The bytes of a skippable frame's head, of a frame's entry in the table, and of its end: the
/// number of frames, a byte of flags and [`TABLE_END`].
const HEAD: u64 = 8;
const ENTRY: usize = 8;
const FOOT: u64 = 9;

/// How many pieces are packed or unpacked at once, one a core. Twice as many are in hand, so that
/// no core waits while the pieces before its own are written.
fn threads() -> usize {
    std::thread::available_parallelism().map_or(4, |n| n.get())
}

/// The file took no more of a state being written, as on a full disk.
#[derive(Debug)]
pub struct Unwritten(pub std::io::Error);

impl std::fmt::Display for Unwritten {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "write the state to the disk: {}", self.0)
    }
}

impl std::error::Error for Unwritten {}

/// zstd did not pack all of a state, as where the host has no memory for it.
#[derive(Debug)]
pub struct Unpacked(String);

impl std::fmt::Display for Unpacked {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "pack the state: {}", self.0)
    }
}

impl std::error::Error for Unpacked {}

/// What packs the piece of an index, each thread's own: zstd, or a test's.
type Packer = Box<dyn FnMut(usize, &[u8]) -> std::io::Result<Vec<u8>>>;

fn zstd_packer() -> std::io::Result<Packer> {
    let mut zstd = zstd::bulk::Compressor::new(LEVEL)?;
    zstd.include_checksum(true)?;
    Ok(Box::new(move |_, piece| zstd.compress(piece)))
}

/// Reads QEMU's stream from `from` to its end into `to`, an empty file, which it leaves whole but
/// not on the disk yet, and counts into `written` what the file holds. `stop` ends the stream where
/// it stands, for a save that is given up, once a read of `from` times out ([`LOOK`]). Every byte
/// read is in the file, or it fails: QEMU counts what it wrote as saved, and ends.
pub fn pack(
    from: &mut dyn Read,
    to: &mut File,
    written: &AtomicU64,
    stop: &AtomicBool,
) -> Result<()> {
    pack_by(from, to, written, stop, &zstd_packer)
}

/// [`pack`], by what `packer` makes for each thread.
fn pack_by(
    from: &mut dyn Read,
    to: &mut File,
    written: &AtomicU64,
    stop: &AtomicBool,
    packer: &(dyn Fn() -> std::io::Result<Packer> + Sync),
) -> Result<()> {
    let threads = threads();
    let (spare, spares) = sync_channel::<Vec<u8>>(threads * 2);
    for _ in 0..threads * 2 {
        let _ = spare.send(Vec::with_capacity(PIECE));
    }
    // Room for every buffer: a send waits for nobody.
    let (read, reads) = sync_channel::<(usize, Vec<u8>)>(threads * 2);
    let (packed, packs) = sync_channel::<Packed>(threads * 2);
    let reads = Mutex::new(reads);
    std::thread::scope(|s| {
        for _ in 0..threads {
            // Each thread's sender drops with it: the writer's channel ends once all have.
            let (reads, packed, spare) = (&reads, packed.clone(), spare.clone());
            s.spawn(move || pack_pieces(reads, &packed, &spare, packer));
        }
        // Theirs alone: where they end early, as the file takes no more, the reader's wait for a
        // buffer ends too.
        drop((packed, spare));
        let writer = s.spawn(|| write_frames(packs, to, written));
        let answer = read_pieces(from, &read, &spares, stop);
        drop(read);
        // The writer's error first: the reader's, that nobody takes its pieces, follows from it.
        let wrote = writer
            .join()
            .unwrap_or_else(|_| Err(anyhow!("its writer died")));
        let (held, read) = (wrote?, answer?);
        if held != read {
            bail!(Unpacked(format!("{held} bytes of its {read} were packed")));
        }
        Ok(())
    })
}

/// A packed piece: its index, how much of the stream it holds, and its frame.
type Packed = (usize, u32, std::io::Result<Vec<u8>>);

/// Cuts `from` into pieces, each in a buffer of `spares`, to its end, and answers how many bytes it
/// read.
fn read_pieces(
    from: &mut dyn Read,
    read: &SyncSender<(usize, Vec<u8>)>,
    spares: &Receiver<Vec<u8>>,
    stop: &AtomicBool,
) -> Result<u64> {
    let mut bytes = 0;
    for index in 0.. {
        #[expect(
            clippy::disallowed_methods,
            reason = "it ends with the threads that pack"
        )]
        let mut piece = spares.recv().context("no thread packs any more")?;
        piece.resize(PIECE, 0);
        let have = fill(from, &mut piece, stop)?;
        piece.truncate(have);
        bytes += have as u64;
        if have > 0 && read.send((index, piece)).is_err() {
            bail!("no thread packs any more");
        }
        if have < PIECE {
            break;
        }
    }
    Ok(bytes)
}

/// Reads `from` until `piece` is full, or to its end, or until `stop` as a read times out: how much
/// of it there is.
fn fill(from: &mut dyn Read, piece: &mut [u8], stop: &AtomicBool) -> Result<usize> {
    let mut have = 0;
    while have < piece.len() {
        match from.read(&mut piece[have..]) {
            Ok(0) => break,
            Ok(n) => have += n,
            Err(e) if passes(&e) => {
                if stop.load(Ordering::SeqCst) {
                    break;
                }
            }
            Err(e) => return Err(e).context("read the state QEMU writes"),
        }
    }
    Ok(have)
}

/// [`pack`] on this thread alone, a piece at a time: for one of several streams.
pub fn pack_alone(
    from: &mut dyn Read,
    to: &mut File,
    written: &AtomicU64,
    stop: &AtomicBool,
) -> Result<()> {
    let unpacked = |e: std::io::Error| Unpacked(e.to_string());
    let mut pack = zstd_packer().map_err(unpacked)?;
    let mut out = Frames::new(to, written);
    let mut piece = vec![0; PIECE];
    for index in 0.. {
        let have = fill(from, &mut piece, stop)?;
        if have > 0 {
            let frame = pack(index, &piece[..have]).map_err(unpacked)?;
            out.put(have as u32, &frame)?;
        }
        if have < PIECE {
            break;
        }
    }
    out.end().map(drop)
}

/// Whether a read or write of a socket that failed with `e` is to be tried again: its timeout
/// passed, or a signal came.
fn passes(e: &std::io::Error) -> bool {
    matches!(
        e.kind(),
        ErrorKind::WouldBlock | ErrorKind::TimedOut | ErrorKind::Interrupted
    )
}

/// Packs pieces until there are no more, or none is taken. A piece that does not pack goes on as
/// its error. A thread with no packer leaves the pieces to the others.
fn pack_pieces(
    reads: &Mutex<Receiver<(usize, Vec<u8>)>>,
    packed: &SyncSender<Packed>,
    spare: &SyncSender<Vec<u8>>,
    packer: &(dyn Fn() -> std::io::Result<Packer> + Sync),
) {
    let Ok(mut pack) = packer() else { return };
    loop {
        #[expect(
            clippy::disallowed_methods,
            reason = "it ends with the thread that reads"
        )]
        let next = reads.lock().unwrap_or_else(PoisonError::into_inner).recv();
        let Ok((index, piece)) = next else { return };
        let frame = pack(index, &piece);
        if packed.send((index, piece.len() as u32, frame)).is_err() {
            return;
        }
        let _ = spare.try_send(piece);
    }
}

/// Writes the frames to `to` in their pieces' order, and the table after them, and answers how much
/// of the stream they hold.
fn write_frames(packs: Receiver<Packed>, to: &mut File, written: &AtomicU64) -> Result<u64> {
    let (mut out, mut early, mut wanted) = (Frames::new(to, written), BTreeMap::new(), 0);
    for (index, bytes, frame) in packs {
        let frame = frame.map_err(|e| Unpacked(e.to_string()))?;
        early.insert(index, (bytes, frame));
        while let Some((bytes, frame)) = early.remove(&wanted) {
            out.put(bytes, &frame)?;
            wanted += 1;
        }
    }
    if !early.is_empty() {
        bail!(Unpacked("a piece of it is missing".to_string()));
    }
    out.end()
}

/// A stream's file as it is written: its frames one after another, and the table at its end.
struct Frames<'a> {
    to: &'a mut File,
    /// What all the files of the state hold.
    written: &'a AtomicU64,
    table: Vec<u8>,
    /// How much of the stream the frames hold.
    held: u64,
    /// Where the next frame goes, and up to where the kernel was asked to write the file out.
    at: u64,
    asked: u64,
}

impl Frames<'_> {
    fn new<'a>(to: &'a mut File, written: &'a AtomicU64) -> Frames<'a> {
        Frames {
            to,
            written,
            table: Vec::new(),
            held: 0,
            at: 0,
            asked: 0,
        }
    }

    /// Writes the next frame, which holds `bytes` of the stream.
    fn put(&mut self, bytes: u32, frame: &[u8]) -> Result<()> {
        self.to.write_all(frame).map_err(Unwritten)?;
        self.table.extend((frame.len() as u32).to_le_bytes());
        self.table.extend(bytes.to_le_bytes());
        self.held += u64::from(bytes);
        self.at += frame.len() as u64;
        self.written
            .fetch_add(frame.len() as u64, Ordering::Relaxed);
        if self.at - self.asked >= WRITE_BACK {
            crate::os::begin_write_back(self.to, self.asked, self.at - self.asked);
            self.asked = self.at;
        }
        Ok(())
    }

    /// Writes the table, and answers how much of the stream the frames hold.
    fn end(self) -> Result<u64> {
        let frames = self.table.len() / ENTRY;
        let mut end = Vec::with_capacity(self.table.len() + (HEAD + FOOT) as usize);
        end.extend(TABLE.to_le_bytes());
        end.extend((self.table.len() as u32 + FOOT as u32).to_le_bytes());
        end.extend(self.table);
        end.extend((frames as u32).to_le_bytes());
        end.push(0);
        end.extend(TABLE_END.to_le_bytes());
        self.to.write_all(&end).map_err(Unwritten)?;
        self.written.fetch_add(end.len() as u64, Ordering::Relaxed);
        Ok(self.held)
    }
}

/// Why a state is not given to QEMU, or not whole.
#[derive(Debug)]
pub enum Broken {
    /// The file is not what a suspend wrote.
    Damaged(String),
    /// The file could not be read.
    Unread(std::io::Error),
    /// QEMU took no more of it, as after its own error, or the load was given up.
    Left,
}

impl std::fmt::Display for Broken {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Broken::Damaged(how) => write!(f, "its saved state is damaged ({how})"),
            Broken::Unread(e) => write!(f, "its saved state could not be read: {e}"),
            Broken::Left => write!(f, "QEMU left the state"),
        }
    }
}

impl std::error::Error for Broken {}

/// A frame's place in the file, and how much of the stream it holds.
struct Frame {
    at: u64,
    len: usize,
    bytes: usize,
}

/// The frames of the state in `file`, by its table, which has to fit the file.
fn frames(file: &File) -> Result<Vec<Frame>, Broken> {
    use crate::os::FileExt;
    let cut = || Broken::Damaged("its end is not there".into());
    let len = file.metadata().map_err(Broken::Unread)?.len();
    let end = len.checked_sub(HEAD + FOOT).ok_or_else(cut)?;
    let mut foot = [0; FOOT as usize];
    file.read_exact_at(&mut foot, len - FOOT)
        .map_err(Broken::Unread)?;
    let word = |b: &[u8], at: usize| u32::from_le_bytes(std::array::from_fn(|i| b[at + i]));
    let count = word(&foot, 0) as usize;
    let table = (count as u64) * ENTRY as u64;
    if word(&foot, 5) != TABLE_END || table > end {
        return Err(cut());
    }
    let mut head = vec![0; HEAD as usize + table as usize];
    let first = end - table;
    file.read_exact_at(&mut head, first)
        .map_err(Broken::Unread)?;
    let wrong = || Broken::Damaged("the table of its pieces is wrong".into());
    if word(&head, 0) != TABLE || u64::from(word(&head, 4)) != table + FOOT {
        return Err(wrong());
    }
    let mut at = 0;
    let frames: Vec<Frame> = head[HEAD as usize..]
        .as_chunks::<ENTRY>()
        .0
        .iter()
        .map(|e| {
            let (len, bytes) = (word(e, 0) as usize, word(e, 4) as usize);
            let frame = Frame { at, len, bytes };
            at += len as u64;
            frame
        })
        .collect();
    let most = zstd::zstd_safe::compress_bound(PIECE);
    if at != first || frames.iter().any(|f| f.bytes > PIECE || f.len > most) {
        return Err(wrong());
    }
    Ok(frames)
}

/// Whether `file` ends as a state does and its table fits it: what a start can tell of it at once.
pub fn check(file: &Path) -> Result<()> {
    let open = File::open(file).map_err(Broken::Unread);
    open.and_then(|f| frames(&f)).map(drop).map_err(Into::into)
}

/// Writes the stream packed in `file` to `to`, each piece once it matches its checksum. `stop` ends
/// it at the next piece, or where `to`'s writes time out ([`LOOK`]).
pub fn unpack(file: &File, to: &mut dyn Write, stop: &AtomicBool) -> Result<(), Broken> {
    let frames = &frames(file)?;
    let threads = threads().min(frames.len().max(1));
    let (spare, spares) = sync_channel::<Vec<u8>>(threads * 2);
    for _ in 0..threads * 2 {
        let _ = spare.send(Vec::with_capacity(PIECE));
    }
    // A thread takes its buffer and then the next frame under one lock, so the frame the writer
    // waits for always has a buffer.
    let next = &Mutex::new((spares, 0));
    let (unpacked, unpacks) = sync_channel::<(usize, Result<Vec<u8>, Broken>)>(threads * 2);
    std::thread::scope(|s| {
        for _ in 0..threads {
            let unpacked = unpacked.clone();
            s.spawn(move || unpack_frames(file, frames, next, &unpacked));
        }
        drop(unpacked);
        let (mut early, mut wanted) = (BTreeMap::new(), 0);
        // Taken by value, so that a return ends the threads, whose sends fail then; `spare` ends
        // the wait for a buffer.
        let (spare, unpacks) = (spare, unpacks);
        for (index, piece) in &unpacks {
            early.insert(index, piece);
            while let Some(piece) = early.remove(&wanted) {
                let piece = piece?;
                write_piece(to, &piece, stop)?;
                wanted += 1;
                let _ = spare.try_send(piece);
            }
        }
        if wanted == frames.len() {
            Ok(())
        } else {
            Err(Broken::Damaged(
                "a piece of it could not be unpacked".into(),
            ))
        }
    })
}

/// [`unpack`] on this thread alone, a piece at a time: for one of several streams.
pub fn unpack_alone(file: &File, to: &mut dyn Write, stop: &AtomicBool) -> Result<(), Broken> {
    let mut zstd = zstd::bulk::Decompressor::new().map_err(Broken::Unread)?;
    let (mut packed, mut piece) = (Vec::new(), Vec::with_capacity(PIECE));
    for (index, frame) in frames(file)?.iter().enumerate() {
        unpack_frame(file, index, frame, &mut zstd, &mut packed, &mut piece)?;
        write_piece(to, &piece, stop)?;
    }
    Ok(())
}

/// Unpacks the frames that `next` gives, until there are no more or none is taken.
fn unpack_frames(
    file: &File,
    frames: &[Frame],
    next: &Mutex<(Receiver<Vec<u8>>, usize)>,
    unpacked: &SyncSender<(usize, Result<Vec<u8>, Broken>)>,
) {
    let Ok(mut zstd) = zstd::bulk::Decompressor::new() else {
        return;
    };
    let mut packed = Vec::new();
    loop {
        let (index, mut piece) = {
            let mut next = next.lock().unwrap_or_else(PoisonError::into_inner);
            if next.1 == frames.len() {
                return;
            }
            #[expect(clippy::disallowed_methods, reason = "it ends with who gives them")]
            let Ok(piece) = next.0.recv() else { return };
            next.1 += 1;
            (next.1 - 1, piece)
        };
        let answer = unpack_frame(
            file,
            index,
            &frames[index],
            &mut zstd,
            &mut packed,
            &mut piece,
        );
        let answer = answer.map(|()| piece);
        if unpacked.send((index, answer)).is_err() {
            return;
        }
    }
}

/// Unpacks frame `index`, which `file` holds as `frame`, into `piece`, in the place of what is there,
/// by way of `packed`.
fn unpack_frame(
    file: &File,
    index: usize,
    frame: &Frame,
    zstd: &mut zstd::bulk::Decompressor,
    packed: &mut Vec<u8>,
    piece: &mut Vec<u8>,
) -> Result<(), Broken> {
    use crate::os::FileExt;
    packed.resize(frame.len, 0);
    piece.clear();
    file.read_exact_at(packed, frame.at)
        .map_err(Broken::Unread)?;
    match zstd.decompress_to_buffer(packed, piece) {
        Ok(n) if n == frame.bytes => Ok(()),
        Ok(n) => Err(Broken::Damaged(format!(
            "piece {index} has {n} bytes, not {}",
            frame.bytes
        ))),
        Err(e) => Err(Broken::Damaged(format!("piece {index}: {e}"))),
    }
}

/// Writes `piece` whole to `to`, QEMU's socket.
fn write_piece(to: &mut dyn Write, mut piece: &[u8], stop: &AtomicBool) -> Result<(), Broken> {
    if stop.load(Ordering::SeqCst) {
        return Err(Broken::Left);
    }
    while !piece.is_empty() {
        match to.write(piece) {
            Ok(0) => return Err(Broken::Left),
            Ok(n) => piece = &piece[n..],
            Err(e) if passes(&e) => {
                if stop.load(Ordering::SeqCst) {
                    return Err(Broken::Left);
                }
            }
            Err(_) => return Err(Broken::Left),
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests;
