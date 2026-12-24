use super::*;
use sha2::Digest;

/// Variables files that a QEMU killed in the middle of OVMF's copy left, gzipped: OVMF of
/// edk2-stable202608 alone, on its own empty file with 40 variables, `S31Keep000` to `039`, and
/// filler, no guest.
const NO_HEADER: &[u8] = include_bytes!("cut-before-the-first-block.fd.gz");
const HALF: &[u8] = include_bytes!("cut-half-way.fd.gz");
/// What the firmware made of [`NO_HEADER`] at its next start, which got no further.
const DEAD: &[u8] = include_bytes!("started-without-a-store.fd.gz");

fn unzipped(gz: &[u8]) -> Vec<u8> {
    let mut b = Vec::new();
    std::io::Read::read_to_end(&mut flate2::read::GzDecoder::new(gz), &mut b).unwrap();
    assert_eq!(b.len(), LAYOUTS[0].len);
    b
}

/// The names of the 40 variables that the store `b` begins with has standing (a state of 0x3f),
/// as the variable driver walks it: each header at 4 bytes, until what is none.
fn kept(b: &[u8]) -> Vec<String> {
    let u32_at = |at: usize| u32::from_le_bytes(b[at..at + 4].try_into().unwrap()) as usize;
    let (mut at, mut names) = (VOLUME + 28, Vec::new());
    while b[at..at + 2] == [0xaa, 0x55] {
        let (name, data) = (u32_at(at + 36), u32_at(at + 40));
        let (words, _) = b[at + 60..at + 60 + name - 2].as_chunks::<2>();
        let text: String = words.iter().map(|w| w[0] as char).collect();
        if b[at + 2] == 0x3f && text.starts_with("S31Keep") {
            names.push(text);
        }
        at = (at + 60 + name + data).next_multiple_of(4);
    }
    names.sort();
    names
}

fn all_forty() -> Vec<String> {
    (0..40).map(|i| format!("S31Keep{i:03}")).collect()
}

/// A store that a kill cut off, before its first block or half way, is the spare area's again,
/// with all its variables, and nothing else of the file changes; a second start finds nothing to
/// do.
#[test]
fn a_store_cut_off_by_a_kill_comes_back_from_the_spare_area() {
    let l = &LAYOUTS[0];
    for (gz, header) in [(NO_HEADER, false), (HALF, true)] {
        let old = unzipped(gz);
        assert_eq!(is_store(&old, l), header);
        assert!(!header || kept(&old).len() < 40);
        let Need::Copy(new) = need(&old) else {
            panic!(
                "no copy for one cut {}",
                if header { "half way" } else { "at once" }
            );
        };
        assert!(is_store(&new, l));
        assert_eq!(kept(&new), all_forty());
        assert_eq!(new[l.store..], old[l.store..]);
        assert_eq!(need(&new), Need::Nothing);
    }
}

/// The spare area is taken for the store only where the work area says that it was finished and
/// the store not, and where it holds a store.
#[test]
fn a_spare_area_that_was_not_finished_is_not_taken() {
    let l = &LAYOUTS[0];
    let old = unzipped(HALF);
    // The one write noted: its header at 32, its record at 72.
    let record = l.work + 32 + ENTRY;
    assert_eq!(old[record] & 7, 0b101, "{:#x}", old[record]);
    let with = |at: usize, byte: u8| {
        let mut b = old.clone();
        b[at] = byte;
        need(&b)
    };
    assert_eq!(with(record, 0xff), Need::Nothing, "the spare not finished");
    assert_eq!(with(record, 0xf9), Need::Nothing, "the store finished");
    assert_eq!(with(record + 8, 1), Need::Nothing, "another block's write");
    assert_eq!(with(l.work + 32, 0xf8), Need::Nothing, "the write done");
    assert_eq!(with(l.work, 0), Need::Nothing, "no work area");
    assert_eq!(
        with(l.spare + 40, 0),
        Need::Nothing,
        "no store in the spare"
    );
    let mut later = old.clone();
    // A write done before it, of the same length.
    let noted = l.work + 32..l.work + 32 + 2 * ENTRY;
    later.copy_within(noted.clone(), noted.end);
    later[noted.start] = 0xf8;
    later[noted.start + ENTRY] = 0xf9;
    assert!(matches!(need(&later), Need::Copy(_)), "the second write");
}

/// A file whose store and spare area are gone, as the firmware leaves one that was cut off before
/// its first block, gets the empty file a new VM has, byte for byte OVMF's own; so does one that
/// is erased whole.
#[test]
fn a_file_without_a_store_is_replaced_by_an_empty_one() {
    let l = &LAYOUTS[0];
    let dead = unzipped(DEAD);
    assert_eq!(dead[40..44], *b"_FVH");
    assert_eq!(dead[VOLUME..l.store], vec![0xff; l.store - VOLUME]);
    let sha = |b: &[u8]| {
        let sum = sha2::Sha256::digest(b);
        sum[..8]
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<String>()
    };
    for old in [dead, vec![0xff; l.len]] {
        let Need::New(new) = need(&old) else {
            panic!("no new file");
        };
        // edk2-ovmf 202608-1's OVMF_VARS.4m.fd, which reims-util gives a new VM.
        assert_eq!(sha(&new), "5d2ac383371b4083");
        assert_eq!(need(&new), Need::Nothing);
    }
    for l in &LAYOUTS {
        assert!(is_store(&empty(l), l), "{:#x}", l.len);
    }
    assert_eq!(need(&[0xff; 4096]), Need::Nothing, "no layout's length");
}

/// A start's step on a VM's file: it is repaired in place and says so; one that is lost is kept
/// under a name of its own, a second one too; one outside the VM's directory is left as it is.
#[test]
fn a_start_puts_the_file_right_and_says_so() {
    let env = crate::testenv::Env::new("firmware-vars");
    let dir = env.root.join("a");
    std::fs::create_dir_all(&dir).unwrap();
    let config = "name = \"a\"\nprofile = \"q35-x86_64\"\ncpus = 4\nmemory_mib = 8192\n\
                  disk = \"disk.img\"\n[q35]\nopencore = \"opencore.qcow2\"\n\
                  firmware_code = \"OVMF_CODE.fd\"\nfirmware_vars = \"OVMF_VARS.fd\"\n";
    std::fs::write(dir.join(crate::vm::CONFIG_FILE), config).unwrap();
    let mut vm = Vm::load(&dir).unwrap();
    let file = dir.join("OVMF_VARS.fd");
    let start = |vm: &Vm| {
        let mut said = Vec::new();
        put_right(vm, &mut |s| said.push(s.to_owned())).unwrap();
        said
    };
    std::fs::write(&file, unzipped(HALF)).unwrap();
    let said = start(&vm);
    assert_eq!(said.len(), 1);
    assert!(said[0].ends_with("nothing is lost"), "{said:?}");
    assert_eq!(kept(&std::fs::read(&file).unwrap()), all_forty());
    assert_eq!(start(&vm), [""; 0]);
    for name in ["OVMF_VARS.fd.broken", "OVMF_VARS.fd.broken-2"] {
        std::fs::write(&file, unzipped(DEAD)).unwrap();
        let said = start(&vm);
        assert_eq!(said.len(), 1);
        assert!(said[0].contains("the startup disk"), "{said:?}");
        assert!(said[0].ends_with(name), "{said:?}");
        assert_eq!(std::fs::read(dir.join(name)).unwrap(), unzipped(DEAD));
        assert_eq!(std::fs::read(&file).unwrap(), empty(&LAYOUTS[0]));
    }
    let shared = env.root.join("shared.fd");
    std::fs::write(&shared, unzipped(HALF)).unwrap();
    vm.config.q35.as_mut().unwrap().firmware_vars = shared.clone();
    assert_eq!(start(&vm), [""; 0]);
    assert_eq!(std::fs::read(&shared).unwrap(), unzipped(HALF));
}

/// A start of a VM does so before it runs QEMU, which this one lacks; one that the host refuses
/// leaves the file as it was.
#[test]
fn a_start_puts_a_cut_off_firmware_store_right_first() {
    let env = crate::testenv::Env::new("firmware-vars-start");
    env.set("REIMS_CTL_QEMU", env.root.join("no-qemu"));
    let mut vm = Vm {
        dir: env.root.join("t"),
        config: crate::vm::tests::x86_64_config(),
    };
    vm.config.q35.as_mut().unwrap().installer = None;
    std::fs::create_dir_all(&vm.dir).unwrap();
    for file in ["disk.qcow2", "opencore.qcow2", "OVMF_CODE.fd"] {
        std::fs::write(vm.dir.join(file), "").unwrap();
    }
    let file = vm.dir.join("OVMF_VARS.fd");
    std::fs::write(&file, unzipped(HALF)).unwrap();
    let host = crate::host::Host::current();
    let extras = crate::runtime::StartExtras::default();
    crate::runtime::start(&vm, host, true, &extras, &mut |_| {}).unwrap_err();
    let repaired = kept(&std::fs::read(&file).unwrap()) == all_forty();
    let allowed = crate::runtime::preflight(&vm, host);
    assert_eq!(repaired, allowed.is_ok(), "{allowed:?}");
}
