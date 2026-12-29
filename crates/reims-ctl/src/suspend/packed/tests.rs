use super::*;
use crate::testenv::Env;
use std::path::PathBuf;

static GO: AtomicBool = AtomicBool::new(false);

/// `bytes` bytes as a guest's memory holds them: pages of zeros, of a pattern, and of noise.
fn memory(bytes: usize) -> Vec<u8> {
    let mut noise = 1u32;
    (0..bytes)
        .map(|at| match (at >> 12) % 3 {
            0 => 0,
            1 => (at >> 4) as u8,
            _ => {
                noise = noise.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (noise >> 24) as u8
            }
        })
        .collect()
}

/// `stream` packed into a file of `env`.
fn packed(env: &Env, stream: &[u8]) -> PathBuf {
    let at = env.root.join("state");
    let written = AtomicU64::new(0);
    let mut file = File::create(&at).unwrap();
    pack(&mut &*stream, &mut file, &written, &GO).unwrap();
    assert_eq!(
        written.into_inner(),
        std::fs::metadata(&at).unwrap().len(),
        "what a save says is written"
    );
    at
}

/// What `file` unpacks to, and how it ended.
fn unpacked(file: &Path) -> (Vec<u8>, Result<(), Broken>) {
    let mut out = Vec::new();
    let answer = unpack(&File::open(file).unwrap(), &mut out, &GO);
    let mut alone = Vec::new();
    let same = unpack_alone(&File::open(file).unwrap(), &mut alone, &GO);
    assert!(alone == out, "one thread gives out the same");
    assert_eq!(format!("{same:?}"), format!("{answer:?}"));
    (out, answer)
}

/// A state comes back byte for byte, whatever its length is to a piece's, and zstd's own reader
/// takes the file as one stream.
#[test]
fn a_packed_state_comes_back_byte_for_byte() {
    let env = Env::new("packed-whole");
    for bytes in [0, 1, PIECE - 1, PIECE, PIECE * 70, PIECE * 5 + 4097] {
        let stream = memory(bytes);
        let file = packed(&env, &stream);
        check(&file).unwrap();
        let (out, answer) = unpacked(&file);
        answer.unwrap();
        assert!(out == stream, "{bytes} bytes");
        let one = zstd::stream::decode_all(File::open(&file).unwrap()).unwrap();
        assert!(one == stream, "{bytes} bytes as one stream");
        let len = std::fs::metadata(&file).unwrap().len() as usize;
        assert!(bytes < PIECE || len < bytes / 2, "{bytes} bytes in {len}");
    }
}

/// Streams that are packed at the same time are each the file they would be alone, and come back the
/// same from one thread too, whatever their lengths.
#[test]
fn streams_packed_at_once_are_each_whole() {
    let env = Env::new("packed-at-once");
    let streams = [0, 1, PIECE, PIECE * 70, PIECE * 5 + 4097, PIECE * 70 + 9].map(memory);
    let alone = streams
        .each_ref()
        .map(|s| std::fs::read(packed(&env, s)).unwrap());
    let at = |i: usize| env.root.join(format!("state-{i}"));
    let written = &AtomicU64::new(5);
    std::thread::scope(|s| {
        let packers = Arc::new(Packers::start(s, streams.len()));
        for (i, stream) in streams.iter().enumerate() {
            let mut to = File::create(at(i)).unwrap();
            let packers = Arc::clone(&packers);
            s.spawn(move || {
                packers.pack(&mut &**stream, &mut to, written, &GO).unwrap();
            });
        }
    });
    for (i, stream) in streams.iter().enumerate() {
        assert!(std::fs::read(at(i)).unwrap() == alone[i], "stream {i}");
        let (out, answer) = unpacked(&at(i));
        answer.unwrap();
        assert!(out == *stream, "stream {i}");
    }
    let bytes: usize = alone.iter().map(Vec::len).sum();
    assert_eq!(written.load(Ordering::SeqCst), 5 + bytes as u64);
}

/// A piece that changed on the disk is found by its checksum, and neither it nor what follows it is
/// given out; a file cut short, or whose table is not its own, is refused before a byte of it is.
#[test]
fn a_damaged_or_cut_state_is_not_given_out() {
    let env = Env::new("packed-damaged");
    let stream = memory(PIECE * 6);
    let file = packed(&env, &stream);
    let whole = std::fs::read(&file).unwrap();
    let broken = |bytes: &[u8]| {
        std::fs::write(&file, bytes).unwrap();
        let checked = check(&file).map_err(|e| format!("{e:#}"));
        let (out, answer) = unpacked(&file);
        (checked, out, answer.unwrap_err().to_string())
    };
    let frames = frames(&File::open(&file).unwrap()).unwrap();
    for wrong in 0..frames.len() {
        let mut bytes = whole.clone();
        bytes[frames[wrong].at as usize + frames[wrong].len / 2] ^= 1;
        let (checked, out, why) = broken(&bytes);
        assert_eq!(checked, Ok(()), "only its piece tells");
        assert!(out == stream[..PIECE * wrong], "piece {wrong}");
        let said = format!("its saved state is damaged (piece {wrong}: ");
        assert!(why.starts_with(&said), "{why}");
    }
    let (table, end) = (whole.len() - (8 + 6 * ENTRY + 9), whole.len());
    for cut in [0, 5, end / 2, table, end - 1] {
        let (checked, out, why) = broken(&whole[..cut]);
        assert_eq!(why, "its saved state is damaged (its end is not there)");
        assert_eq!((checked, out), (Err(why), Vec::new()), "cut to {cut}");
    }
    for changed in [table, table + 8] {
        let mut bytes = whole.clone();
        bytes[changed] ^= 1;
        let (checked, out, why) = broken(&bytes);
        assert_eq!(
            why,
            "its saved state is damaged (the table of its pieces is wrong)"
        );
        assert_eq!((checked, out), (Err(why), Vec::new()));
    }
}

/// A file that takes no more ends the save with that reason, though QEMU has more to write, and a
/// QEMU that reads no more ends the load.
#[test]
fn an_end_that_takes_no_more_ends_it() {
    let env = Env::new("packed-ends");
    let file = packed(&env, &memory(PIECE * 80));
    let mut only_read = File::open(&file).unwrap();
    let written = AtomicU64::new(0);
    let e = pack(&mut std::io::repeat(7), &mut only_read, &written, &GO).unwrap_err();
    assert!(e.is::<Unwritten>(), "{e:#}");

    struct Closes(usize);
    impl Write for Closes {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.0 += 1;
            if self.0 > 3 {
                return Err(ErrorKind::BrokenPipe.into());
            }
            Ok(bytes.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let answer = unpack(&File::open(&file).unwrap(), &mut Closes(0), &GO);
    assert!(matches!(answer, Err(Broken::Left)), "{answer:?}");
}

/// A stream whose file takes no more ends with that reason, though QEMU has more to write, and the
/// others are packed whole meanwhile, as they are while QEMU gives nothing on one.
#[test]
fn a_stream_that_ends_or_waits_holds_no_other() {
    /// Gives nothing until the others are packed.
    struct Waits(std::sync::mpsc::Receiver<()>);
    impl Read for Waits {
        fn read(&mut self, _: &mut [u8]) -> std::io::Result<usize> {
            match self.0.try_recv() {
                Err(std::sync::mpsc::TryRecvError::Empty) => Err(ErrorKind::WouldBlock.into()),
                _ => Ok(0),
            }
        }
    }
    let env = Env::new("packed-beside");
    let stream = memory(PIECE * 90);
    let whole = std::fs::read(packed(&env, &stream)).unwrap();
    let file = |name: &str| File::create(env.root.join(name)).unwrap();
    let written = &AtomicU64::new(0);
    let (packs, waits) = std::sync::mpsc::channel();
    let (mut full, mut empty) = (File::open(env.root.join("state")).unwrap(), file("empty"));
    std::thread::scope(|s| {
        let packers = Arc::new(Packers::start(s, 3));
        let p = Arc::clone(&packers);
        let waiting = s.spawn(move || p.pack(&mut Waits(waits), &mut empty, written, &GO));
        let p = Arc::clone(&packers);
        let full = s.spawn(move || p.pack(&mut std::io::repeat(7), &mut full, written, &GO));
        packers
            .pack(&mut &*stream, &mut file("beside"), written, &GO)
            .unwrap();
        let e = full.join().unwrap().unwrap_err();
        assert!(e.is::<Unwritten>(), "{e:#}");
        drop(packs);
        waiting.join().unwrap().unwrap();
    });
    assert!(std::fs::read(env.root.join("beside")).unwrap() == whole);
}

/// More than one thread packs a stream, also where the state has as many streams as a VM gives: a
/// host with more CPU threads than the VM has channels leaves none of them idle.
#[test]
fn every_thread_packs_whichever_stream_has_a_piece() {
    let env = Env::new("packed-shared");
    let threads = threads();
    let together = Arc::new(std::sync::Barrier::new(threads));
    let packer: &(dyn Fn() -> std::io::Result<Packer> + Sync) = &|| {
        let (mut zstd, mut first) = (zstd_packer()?, true);
        let together = Arc::clone(&together);
        Ok(Box::new(move |index, piece| {
            if std::mem::take(&mut first) {
                together.wait();
            }
            zstd(index, piece)
        }))
    };
    let stream = memory(PIECE * threads);
    let mut to = File::create(env.root.join("state")).unwrap();
    std::thread::scope(|s| {
        let packers = Packers::start_with(s, 9, packer);
        packers.pack(&mut &*stream, &mut to, &AtomicU64::new(0), &GO)
    })
    .unwrap();
}

/// A state is whole only with every byte that was read of it in the file: where a piece does not
/// pack, the last or one before, or no thread can pack at all, the save fails, so its VM runs on.
#[test]
fn a_piece_that_is_not_packed_fails_the_save() {
    let env = Env::new("packed-short");
    let ends = |stream: &[u8], packer: &(dyn Fn() -> std::io::Result<Packer> + Sync)| {
        let mut to = File::create(env.root.join("state")).unwrap();
        let e = std::thread::scope(|s| {
            Packers::start_with(s, 1, packer).pack(&mut &*stream, &mut to, &AtomicU64::new(0), &GO)
        })
        .unwrap_err();
        assert!(e.is::<Unpacked>(), "{e:#}");
        e.to_string()
    };
    for (pieces, lost) in [(1, 0), (6, 5), (6, 2), (40, 20), (40, 39)] {
        let said = ends(&memory(PIECE * pieces), &|| {
            let mut zstd = zstd_packer()?;
            Ok(Box::new(move |index, piece| match index {
                i if i == lost => Err(ErrorKind::OutOfMemory.into()),
                _ => zstd(index, piece),
            }))
        });
        let why = std::io::Error::from(ErrorKind::OutOfMemory);
        assert_eq!(said, format!("pack the state: {why}"), "{lost} of {pieces}");
    }
    // As the threads end before the piece is there or after it.
    let said = ends(&memory(9), &|| Err(ErrorKind::OutOfMemory.into()));
    let either = ["no thread packs any more", "0 bytes of its 9 were packed"];
    assert!(
        either
            .iter()
            .any(|w| said == format!("pack the state: {w}")),
        "{said}"
    );
}

/// A save or a load that is given up ends at its socket's next timeout, though QEMU, which stands
/// still, writes and reads nothing.
#[test]
fn a_given_up_state_ends_at_the_next_timeout() {
    struct Still;
    impl Read for Still {
        fn read(&mut self, _: &mut [u8]) -> std::io::Result<usize> {
            Err(ErrorKind::WouldBlock.into())
        }
    }
    impl Write for Still {
        fn write(&mut self, _: &[u8]) -> std::io::Result<usize> {
            Err(ErrorKind::WouldBlock.into())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let env = Env::new("packed-given-up");
    let file = packed(&env, &memory(PIECE * 3));
    let stop = AtomicBool::new(true);
    let mut to = File::create(env.root.join("other")).unwrap();
    pack(&mut Still, &mut to, &AtomicU64::new(0), &stop).unwrap();
    let answer = unpack(&File::open(&file).unwrap(), &mut Still, &stop);
    assert!(matches!(answer, Err(Broken::Left)), "{answer:?}");
}
