//! A whole restore, as reims-ctl and the CLI run it: from an IPSW to a VM's directory holding
//! `disk.img`, `aux.img`, `aux.img.trimmed` and `machine-identifier.bin` (docs/design.md). The
//! restore writes the disk itself, on any host: it reads the IPSW where it lies, has Apple's TSS
//! sign the VM's tickets, and lays out the GPT, the three APFS containers and NVRAM as a fresh
//! restore by Virtualization.framework leaves them. No VM runs, and none of Apple's code.

use std::fs::{File, OpenOptions};
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::SystemTime;

use anyhow::{Context, Result, bail, ensure};
use plist::{Dictionary, Value};
use uuid::Uuid;

use crate::aea::AppleKeyService;
use crate::aux::{self, Nvram};
use crate::gpt::Table;
use crate::ipsw::Ipsw;
use crate::manifest::{BuildManifest, VARIANT_ERASE, VARIANT_INSTALL};
use crate::tss::{self, ApNonces, ApTicket, TssClient};
use crate::{anchors, containers, image, img4, kernelcache, plan, policy, policy_nonce};

/// A restore to run.
#[derive(Debug, Clone)]
pub struct Restore {
    /// The IPSW, a local file.
    pub ipsw: PathBuf,
    /// The VM's directory: it exists and holds none of the files a restore writes.
    pub dir: PathBuf,
    /// The disk's size in bytes.
    pub disk_size: u64,
    /// The VM's ECID; random when `None`.
    pub ecid: Option<u64>,
}

/// What a restore reports as it goes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Event {
    /// A step began: a short sentence.
    Step(String),
    /// Progress through a long step.
    Progress {
        /// What is progressing.
        what: String,
        /// How far it is.
        done: u64,
        /// Where it ends.
        total: u64,
    },
    /// A line for the log.
    Note(String),
}

/// A finished restore.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Restored {
    /// The VM's ECID.
    pub ecid: u64,
    /// The macOS version restored, such as `15.6.1`.
    pub version: String,
    /// Its build, such as `24G90`.
    pub build: String,
}

/// The files a restore leaves in the VM's directory.
pub const DISK: &str = "disk.img";
/// The auxiliary storage in Virtualization.framework's form, with its 16 KiB header.
pub const AUX: &str = "aux.img";
/// The auxiliary storage as QEMU attaches it.
pub const AUX_TRIMMED: &str = "aux.img.trimmed";
/// The ECID in Virtualization.framework's form, a binary plist `{ECID: n}`.
pub const MACHINE_IDENTIFIER: &str = "machine-identifier.bin";
/// Ambrosia's configuration bundle of the patches that swap the guest's LocalPolicy anchors for
/// the project's and refuse its local policy nonce updates.
pub const CONFIG: &str = "config.cpio";
/// Until [`finish_eacs`]: the iBoot system container's partition as the
/// restore wrote it, sparse.
pub const EACS_ISC: &str = "isc.pre-eacs";
/// Until [`finish_eacs`]: the auxiliary storage as the restore wrote it.
pub const EACS_AUX: &str = "aux.pre-eacs";
/// Until [`finish_eacs`]: the disk as the restore wrote it, a clone where the file system makes
/// one, for [`finish_eacs`] to start the VM again from after a first boot whose EACS failed.
pub const EACS_DISK: &str = "disk.pre-eacs";
/// Until [`finish_eacs`]: how many first boots failed EACS and had the VM started again.
pub const EACS_TRIES: &str = "eacs-tries";
/// The first boots a VM gets to make its Data volume by EACS before [`finish_eacs`] gives up.
pub const EACS_MAX_TRIES: u32 = 3;
/// Until [`finish_eacs`]: how many first boots made the Data volume but left EACS's request on
/// Preboot ([`eacs_request_left`]), each readied for one more first boot.
pub const EACS_AGAIN: &str = "eacs-again";

/// The auxiliary storage's size as QEMU attaches it.
const AUX_SIZE: u64 = aux::SIZE as u64;

/// The smallest disk a restore makes. A restored system takes 25.1 GiB of 27.2.1's 64 GiB disk
/// (Virtualization.framework) **[measured]**; below 32 GiB the system has little room to run in.
pub const MIN_DISK: u64 = 32 << 30;

/// The values a restore draws at random, which bind the VM's tickets and policies to it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Secrets {
    /// The VM's ECID.
    pub ecid: u64,
    /// The AP nonce the boot manifest and the Cryptex1 ticket carry (`BNCH`, `cnch`).
    pub nonces: ApNonces,
    /// NVRAM's policy nonces and the disk's GUIDs.
    pub nvram: Nvram,
}

/// Runs a restore. `events` hears its steps; setting `cancel` stops it between steps. On
/// success the VM's files are in `r.dir`; otherwise none of them is.
pub fn run(r: &Restore, events: &mut dyn FnMut(Event), cancel: &AtomicBool) -> Result<Restored> {
    let step = |events: &mut dyn FnMut(Event), s: &str| events(Event::Step(s.to_owned()));

    step(events, "Reading the IPSW");
    let ipsw = Ipsw::open(&r.ipsw)?;
    let bm = BuildManifest::parse(&ipsw.read("BuildManifest.plist")?)
        .with_context(|| format!("read {}'s BuildManifest.plist", r.ipsw.display()))?;
    let version = bm.product_version()?.to_owned();
    let build = bm.build_version()?.to_owned();
    let (install, erase) = match (
        bm.vma2_identity(VARIANT_INSTALL),
        bm.vma2_identity(VARIANT_ERASE),
    ) {
        (Ok(i), Ok(e)) => (i, e),
        _ => bail!(
            "{} (macOS {version}, {build}) has no virtual Mac build identity: a restore needs a \
             UniversalMac IPSW of macOS 14 or later",
            r.ipsw.display()
        ),
    };
    events(Event::Note(format!("macOS {version} ({build})")));
    events(Event::Note(
        "macOS makes its Data volume at its first boot: the restore leaves it out".into(),
    ));

    check_dir(&r.dir)?;
    ensure!(
        r.disk_size >= MIN_DISK,
        "a {} disk is too small for macOS: give it at least {}",
        gib(r.disk_size),
        gib(MIN_DISK)
    );
    let table = Table::layout(r.disk_size)?;
    let secrets = Secrets::generate(r.ecid, &table)?;
    cancelled(cancel)?;

    step(events, "Reading the system image");
    let keys = AppleKeyService::default();
    let os = install
        .component("OS")?
        .path()
        .context("the manifest's OS has no path")?
        .to_owned();
    let container = image::open_container(&ipsw, &os, &keys)?;
    let system = container.system_volume()?;
    let mut images = 0;
    for m in plan::copied_images(&install)? {
        images += ipsw.member(&m)?.size;
    }
    let need = space_needed(
        system.sb.alloc_count * u64::from(container.block_size()),
        images,
    );
    check_space(&r.dir, free_space(&r.dir)?, need)?;
    cancelled(cancel)?;

    step(events, "Asking Apple to sign the VM's tickets");
    let tss = TssClient::new();
    let boot_manifest: Arc<[u8]> = tss
        .ap_ticket(&install, ApTicket::Boot, secrets.ecid, &secrets.nonces)?
        .into();
    let sfr_manifest: Arc<[u8]> = tss
        .ap_ticket(&erase, ApTicket::Sfr, secrets.ecid, &secrets.nonces)?
        .into();
    let cryptex1: Arc<[u8]> = tss
        .cryptex1_ticket(&install, secrets.ecid, &secrets.nonces.ap_nonce)?
        .into();
    let ronh = img4::sha384(secrets.nvram.recovery_policy_nonce());
    let mut args = Dictionary::new();
    args.insert(
        "Ap,NextStageIM4MHash".into(),
        Value::Data(img4::sha384(&sfr_manifest).to_vec()),
    );
    args.insert(
        "Ap,RecoveryOSPolicyNonceHash".into(),
        Value::Data(ronh.to_vec()),
    );
    args.insert(
        "Ap,VolumeUUID".into(),
        Value::String(plan::RECOVERY_GROUP.to_string().to_uppercase()),
    );
    let recovery_os_policy = img4::stitch_img4(
        &img4::LPOL_IM4P,
        &tss.local_policy_ticket(&erase, &args, secrets.ecid)?,
    );
    cancelled(cancel)?;

    // The project's chain, built at the guest's lengths, signs the policies, and Ambrosia's
    // bundle swaps it in for the guest's anchors and refuses the guest's local policy nonce
    // updates (crate::anchors, crate::policy_nonce).
    step(events, "Signing the VM's LocalPolicies");
    let (signer, bundle) = {
        let kernel = install
            .component("KernelCache")?
            .path()
            .context("the manifest's KernelCache has no path")?;
        let kc = kernelcache::decompress(&ipsw.read(kernel)?)
            .with_context(|| format!("read {kernel}"))?;
        let fs = kernelcache::FileSet::parse(&kc)?;
        let guest = anchors::guest(&fs)
            .with_context(|| format!("find the LocalPolicy anchors in {kernel}"))?;
        let refusal = policy_nonce::refusal(&fs).with_context(|| {
            format!("find the local policy nonce update's beginning in {kernel}")
        })?;
        drop(fs);
        drop(kc);
        let keys = anchors::Keys::project();
        let chain = anchors::chain(&guest, &keys)?;
        let signer = policy::Signer::with_key(keys.leaf, &[&chain.intermediate, &chain.leaf])?;
        let mut config = anchors::config(&guest, &chain);
        policy_nonce::add_to(&mut config, &refusal);
        (signer, anchors::config_bundle(&config)?)
    };
    let boot = img4::parse_im4m(&boot_manifest).context("read the boot manifest")?;
    let prop = |k: &str| {
        boot.props
            .get(k)
            .with_context(|| format!("the boot manifest has no {k}"))
    };
    let binding = policy::Binding {
        ecid: secrets.ecid,
        chip: prop("CHIP")?.as_int().context("CHIP")?,
        board: prop("BORD")?.as_int().context("BORD")?,
        security_domain: prop("SDOM")?.as_int().context("SDOM")?,
        love: prop("love")?.as_data().context("love")?.to_vec(),
        boot_manifest_hash: img4::sha384(&boot_manifest),
        cryptex1_ticket_hash: img4::sha384(&cryptex1),
        local_nonce: *secrets.nvram.local_policy_nonce(),
        remote_nonce: *secrets.nvram.remote_policy_nonce(),
        group: secrets.nvram.group,
    };
    let names: Vec<String> = ipsw.names().map(str::to_owned).collect();
    let has = |n: &str| ipsw.has(n);
    let the_plan = plan::plan(&plan::Inputs {
        manifest: &bm,
        has: &has,
        names: &names,
        install,
        erase,
        ecid: secrets.ecid,
        group: secrets.nvram.group,
        boot_manifest,
        sfr_manifest: sfr_manifest.clone(),
        cryptex1_ticket: cryptex1,
        policy: (
            binding.file_name(policy::Kind::MacOs),
            binding.sign(policy::Kind::MacOs, &signer).into(),
        ),
        policy_recovery: (
            binding.file_name(policy::Kind::Recovery),
            binding.sign(policy::Kind::Recovery, &signer).into(),
        ),
        recovery_os_policy: recovery_os_policy.into(),
        ronh: ronh.iter().map(|b| format!("{b:02X}")).collect(),
        eacs_store: table.main().guid,
    })?;
    cancelled(cancel)?;

    let aux = aux::trimmed(&secrets.nvram, &sfr_manifest)?;
    step(events, "Making the VM's disks");
    let files = Files::new(&r.dir);
    if let Err(e) = files.make(r.disk_size) {
        files.discard();
        return Err(e);
    }
    let src = containers::Sources {
        ipsw: &ipsw,
        keys: &keys,
        root_hash: None,
        t: nanos(SystemTime::now()),
        key_os_version: reims_apfs::write::key_os_version(&build)
            .with_context(|| format!("macOS {version}'s build {build} is not of the form 23G93"))?,
    };
    let written = write(&files, &table, &aux, &the_plan, src, events, cancel)
        .and_then(|()| files.keep_for_eacs(&table))
        .and_then(|()| files.keep_disk_for_eacs());
    if let Ok(Some(used)) = &written {
        events(Event::Note(format!(
            "kept a copy of the restored disk, {}, for finish-eacs to start the VM again from \
             if its first boot fails: this file system makes no clones",
            gib(*used)
        )));
    }
    match written.and_then(|_| files.finish(secrets.ecid, &bundle)) {
        Ok(()) => Ok(Restored {
            ecid: secrets.ecid,
            version,
            build,
        }),
        Err(e) => {
            files.discard();
            Err(e)
        }
    }
}

impl Secrets {
    /// Draws them, with `ecid` when given, for a disk of `table`.
    pub fn generate(ecid: Option<u64>, table: &Table) -> Result<Self> {
        let ecid = match ecid {
            Some(e) => e,
            None => tss::random_ecid()?,
        };
        let mut policy_nonces = [[0u8; 16]; 7];
        for n in &mut policy_nonces {
            getrandom::fill(n).map_err(|e| anyhow::anyhow!("no random bytes for a nonce: {e}"))?;
        }
        Ok(Self {
            ecid,
            nonces: ApNonces::generate()?,
            nvram: Nvram {
                policy_nonces,
                container: table.main().guid,
                group: Uuid::new_v4(),
            },
        })
    }
}

/// Writes the disk's table, its containers as `plan` lays them out (the main container's system
/// volume sealed first, so its boot directories carry the seal's root hash), and the auxiliary
/// storage `aux` into the restore's files.
fn write(
    files: &Files,
    table: &Table,
    aux: &[u8],
    plan: &plan::Plan,
    mut src: containers::Sources,
    events: &mut dyn FnMut(Event),
    cancel: &AtomicBool,
) -> Result<()> {
    let mut disk = OpenOptions::new()
        .write(true)
        .open(files.part(DISK))
        .context("open the disk")?;
    table
        .write(&mut disk)
        .context("write the disk's partition table")?;
    for (what, part, volumes) in [
        (
            "Sealing the system volume and writing the main container",
            table.main(),
            &plan.main,
        ),
        ("Writing the iBoot system container", table.isc(), &plan.isc),
        (
            "Writing the recoveryOS container",
            table.recovery(),
            &plan.recovery,
        ),
    ] {
        cancelled(cancel)?;
        events(Event::Step(what.to_owned()));
        containers::write_container(&mut disk, part, volumes, &mut src)?;
    }
    disk.sync_all().context("flush the disk")?;
    let mut trimmed = OpenOptions::new()
        .write(true)
        .open(files.part(AUX_TRIMMED))
        .context("open the auxiliary storage")?;
    trimmed
        .write_all(aux)
        .context("write the auxiliary storage")?;
    Ok(())
}

/// `t` in nanoseconds since 1970.
fn nanos(t: SystemTime) -> u64 {
    t.duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| u64::try_from(d.as_nanos()).unwrap_or(u64::MAX))
}

/// Fails once `cancel` is set, between the steps that don't watch it themselves.
fn cancelled(cancel: &AtomicBool) -> Result<()> {
    ensure!(!cancel.load(Ordering::SeqCst), "the restore was cancelled");
    Ok(())
}

/// What a restore writes beyond the system volume and the images it copies: the plan's own files
/// (86 MB on 14.6.1), the copies kept for [`finish_eacs`] and APFS's metadata, with room to
/// spare.
const SLACK: u64 = 2 << 30;

/// The space a restore writes: the system volume as the OS image allocates it (`system` bytes),
/// the images it copies whole (`images` bytes, as the IPSW stores them, which an encrypted
/// archive's plaintext is within), the rest within [`SLACK`], and the auxiliary storage twice
/// over (`aux.img.trimmed` and `aux.img`). Every file is written uncompressed.
pub fn space_needed(system: u64, images: u64) -> u64 {
    system + images + SLACK + 2 * AUX_SIZE
}

/// The space free to this user on the file system `path` is on, or would be made on: that of
/// the nearest directory above it that exists.
pub fn free_space(path: &Path) -> Result<u64> {
    let mut p = path;
    while !p.exists() {
        p = p.parent().context("no directory above it exists")?;
    }
    crate::sys::free_space(p)
}

/// Refuses a restore into `dir` where `free` (the space free there) is short of `need`, saying
/// how much it needs.
pub fn check_space(dir: &Path, free: u64, need: u64) -> Result<()> {
    ensure!(
        free >= need,
        "the restore needs about {} free in {}, and there are {}: free some space, or restore \
         onto another disk",
        gib(need),
        dir.display(),
        gib(free)
    );
    Ok(())
}

fn gib(bytes: u64) -> String {
    format!("{:.1} GiB", bytes as f64 / (1u64 << 30) as f64)
}

/// Refuses a directory that doesn't exist or already holds a restore's files.
fn check_dir(dir: &Path) -> Result<()> {
    ensure!(
        dir.is_dir(),
        "{} is not a directory: make the VM's directory first",
        dir.display()
    );
    for f in [
        DISK,
        AUX,
        AUX_TRIMMED,
        CONFIG,
        MACHINE_IDENTIFIER,
        EACS_ISC,
        EACS_AUX,
        EACS_DISK,
        EACS_TRIES,
        EACS_AGAIN,
    ] {
        ensure!(
            !dir.join(f).exists(),
            "{} already holds {f}: restore into an empty VM directory",
            dir.display()
        );
    }
    Ok(())
}

/// The restore's files in the VM's directory, under temporary names until it succeeds.
struct Files {
    dir: PathBuf,
}

impl Files {
    fn new(dir: &Path) -> Self {
        Self {
            dir: dir.to_owned(),
        }
    }

    fn part(&self, name: &str) -> PathBuf {
        self.dir.join(format!("{name}.part"))
    }

    fn make(&self, disk_size: u64) -> Result<()> {
        for (name, size) in [(DISK, disk_size), (AUX_TRIMMED, AUX_SIZE)] {
            let p = self.part(name);
            let f = File::create(&p).with_context(|| format!("make {}", p.display()))?;
            let _ = crate::sys::set_sparse(&f);
            f.set_len(size)
                .with_context(|| format!("size {} to {size} bytes", p.display()))?;
        }
        Ok(())
    }

    /// Keeps the iBoot system container's partition of the disk and the auxiliary storage as
    /// written, for [`finish_eacs`].
    fn keep_for_eacs(&self, table: &Table) -> Result<()> {
        let disk = File::open(self.part(DISK)).context("open the disk")?;
        let isc = table.isc();
        copy_sparse(&disk, isc.offset(), isc.len(), &self.part(EACS_ISC), 0)?;
        let aux = File::open(self.part(AUX_TRIMMED)).context("open the auxiliary storage")?;
        copy_sparse(&aux, 0, AUX_SIZE, &self.part(EACS_AUX), 0)
    }

    /// Keeps the disk as written for [`finish_eacs`] to start the VM again from: a clone, which
    /// takes no space, where the file system makes one, else a sparse copy, once the space it
    /// takes is free. Returns the bytes a copy takes, `None` for a clone.
    fn keep_disk_for_eacs(&self) -> Result<Option<u64>> {
        self.keep_disk_for_eacs_with(&clone_file)
    }

    /// [`Files::keep_disk_for_eacs`], making the clone with `clone`, whose refusal, for any
    /// reason, falls back to the sparse copy.
    fn keep_disk_for_eacs_with(&self, clone: &dyn Fn(&Path, &Path) -> bool) -> Result<Option<u64>> {
        let (from, to) = (self.part(DISK), self.part(EACS_DISK));
        if clone(&from, &to) {
            return Ok(None);
        }
        let f = File::open(&from).context("open the disk")?;
        let m = f.metadata()?;
        let used = crate::sys::allocated_at(&from, &m);
        check_space(&self.dir, free_space(&self.dir)?, used)?;
        copy_sparse(&f, 0, m.len(), &to, 0)?;
        Ok(Some(used))
    }

    /// Writes `aux.img`, the machine identifier and the anchor bundle, and moves the disks into
    /// place, with the copies [`finish_eacs`] puts back.
    fn finish(&self, ecid: u64, bundle: &[u8]) -> Result<()> {
        let p = self.part(CONFIG);
        std::fs::write(&p, bundle).with_context(|| format!("write {}", p.display()))?;
        let aux = self.part(AUX);
        {
            let mut out = File::create(&aux).with_context(|| format!("make {}", aux.display()))?;
            out.write_all(&aux::vz_header())?;
            let mut trimmed = File::open(self.part(AUX_TRIMMED))?;
            std::io::copy(&mut trimmed, &mut out)
                .with_context(|| format!("write {}", aux.display()))?;
            out.sync_all()?;
        }
        let id = self.part(MACHINE_IDENTIFIER);
        machine_identifier(ecid)
            .to_file_binary(&id)
            .with_context(|| format!("write {}", id.display()))?;
        for name in [DISK, AUX_TRIMMED, EACS_DISK] {
            let p = self.part(name);
            if name == EACS_DISK && !p.exists() {
                continue;
            }
            OpenOptions::new()
                .write(true)
                .open(&p)
                .and_then(|f| f.sync_all())
                .with_context(|| format!("flush {}", p.display()))?;
        }
        // The machine identifier goes last; a failed move takes back those made before it.
        let mut moved = Vec::new();
        for name in [
            DISK,
            AUX_TRIMMED,
            AUX,
            CONFIG,
            EACS_ISC,
            EACS_AUX,
            EACS_DISK,
            MACHINE_IDENTIFIER,
        ] {
            // The disk's copy is kept by every restore (keep_disk_for_eacs); the tests' own
            // restores make none.
            if name == EACS_DISK && !self.part(name).exists() {
                continue;
            }
            let to = self.dir.join(name);
            if let Err(e) = std::fs::rename(self.part(name), &to) {
                for m in moved {
                    let _ = std::fs::remove_file(m);
                }
                return Err(e).with_context(|| format!("move {} into place", to.display()));
            }
            moved.push(to);
        }
        if let Ok(d) = File::open(&self.dir) {
            let _ = d.sync_all();
        }
        Ok(())
    }

    fn discard(&self) {
        for name in [
            DISK,
            AUX_TRIMMED,
            AUX,
            CONFIG,
            MACHINE_IDENTIFIER,
            EACS_ISC,
            EACS_AUX,
            EACS_DISK,
        ] {
            let _ = std::fs::remove_file(self.part(name));
        }
    }
}

/// Makes `to` a clone of `from` that shares its blocks, where the file system makes one: APFS
/// (`clonefile`), btrfs or XFS (`FICLONE`). Returns false, leaving no `to`, where it doesn't.
fn clone_file(from: &Path, to: &Path) -> bool {
    #[cfg(target_os = "macos")]
    {
        let (Ok(f), Ok(t)) = (
            std::ffi::CString::new(from.as_os_str().as_encoded_bytes()),
            std::ffi::CString::new(to.as_os_str().as_encoded_bytes()),
        ) else {
            return false;
        };
        // SAFETY: both are NUL-terminated paths that live across the call.
        unsafe { libc::clonefile(f.as_ptr(), t.as_ptr(), 0) == 0 }
    }
    #[cfg(target_os = "linux")]
    {
        use std::os::fd::AsRawFd as _;
        let Ok(f) = File::open(from) else {
            return false;
        };
        let Ok(t) = File::create(to) else {
            return false;
        };
        // SAFETY: FICLONE takes the source's descriptor; both stay open across the call.
        if unsafe { libc::ioctl(t.as_raw_fd(), libc::FICLONE, f.as_raw_fd()) } == 0 {
            return true;
        }
        drop(t);
        let _ = std::fs::remove_file(to);
        false
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    {
        let _ = (from, to);
        false
    }
}

/// Copies `len` bytes of `from` at `at` into a new file `to` at `to_at`, writing only the 4 KiB
/// blocks that aren't all zeroes, so the copy stays sparse.
fn copy_sparse(from: &File, at: u64, len: u64, to: &Path, to_at: u64) -> Result<()> {
    use reims_apfs::file_at::FileAt as _;
    let out = File::create(to).with_context(|| format!("make {}", to.display()))?;
    let _ = crate::sys::set_sparse(&out);
    out.set_len(to_at + len)?;
    let mut buf = vec![0u8; 1 << 20];
    let mut done = 0;
    while done < len {
        let n = buf
            .len()
            .min(usize::try_from(len - done).unwrap_or(usize::MAX));
        from.read_exact_at(&mut buf[..n], at + done)
            .with_context(|| format!("read {n} bytes at {}", at + done))?;
        for (i, b) in buf[..n].chunks(4096).enumerate() {
            if b.iter().any(|x| *x != 0) {
                out.write_all_at(b, to_at + done + (i * 4096) as u64)
                    .with_context(|| format!("write {}", to.display()))?;
            }
        }
        done += n as u64;
    }
    out.sync_all()?;
    Ok(())
}

/// Makes a VM whose restore left its Data volume to EACS bootable, after
/// its first boot made the Data volume and reset: puts the iBoot system container back as the
/// restore wrote it (EACS deleted the macOS LocalPolicy, which only the restore can sign) and the
/// policy nonces back into NVRAM ([`aux::put_back_policy_entries`]), keeping what the guest
/// wrote in the auxiliary storage, its keys in the ean storage among it; then removes the copies.
/// Refuses before the guest's keystore has made its keys. After a first boot whose EACS failed
/// ([`aux::recovery_boot_mode`]) it starts the VM again instead ([`start_again`]). After one that
/// made the Data volume but left EACS's request on Preboot ([`eacs_request_left`]), which would
/// have the next boot run EACS again and delete what this puts back, it puts the same back but
/// keeps the copies, counts the boot in [`EACS_AGAIN`] and asks for one more first boot; after
/// [`EACS_MAX_TRIES`] such boots it leaves the VM as it is. A run cut short can run again.
pub fn finish_eacs(dir: &Path) -> Result<()> {
    use reims_apfs::file_at::FileAt as _;
    let (isc, pre_aux) = (dir.join(EACS_ISC), dir.join(EACS_AUX));
    ensure!(
        isc.is_file() && pre_aux.is_file(),
        "{} holds no restore waiting for its first boot's EACS",
        dir.display()
    );
    let mut a = std::fs::read(dir.join(AUX_TRIMMED))
        .with_context(|| format!("read {}", dir.join(AUX_TRIMMED).display()))?;
    ensure!(
        a.len() == aux::SIZE,
        "{AUX_TRIMMED} is not {} bytes",
        aux::SIZE
    );
    if aux::recovery_boot_mode(&a) {
        return start_again(dir);
    }
    ensure!(
        aux::ean_entries(&a[aux::EAN_AT..]).is_some_and(|n| n > 1),
        "the VM's first boot hasn't made its keys yet: boot it once, until macOS has made its \
         Data volume and reset, then finish"
    );
    let left = eacs_request_left(&dir.join(DISK))?;
    let again = dir.join(EACS_AGAIN);
    let boots_left_it = match &left {
        Some(path) => {
            let n = std::fs::read_to_string(&again)
                .ok()
                .and_then(|s| s.trim().parse::<u32>().ok())
                .unwrap_or(0)
                + 1;
            ensure!(
                n < EACS_MAX_TRIES,
                "macOS's first boot made its Data volume but left the request for it on Preboot \
                 ({path}) in all {EACS_MAX_TRIES} tries, so every boot makes it again: restore \
                 the VM again"
            );
            n
        }
        None => 0,
    };
    let restored =
        std::fs::read(&pre_aux).with_context(|| format!("read {}", pre_aux.display()))?;
    aux::put_back_policy_entries(&mut a, &restored)?;

    let disk = OpenOptions::new()
        .read(true)
        .write(true)
        .open(dir.join(DISK))
        .context("open the disk")?;
    let t = reims_apfs::gpt::read(&disk).context("read the disk's partition table")?;
    let p = t
        .partitions
        .iter()
        .find(|p| p.index == 1)
        .context("the disk has no first partition")?;
    let (at, len) = (
        p.first_lba * t.sector_size,
        (p.last_lba + 1 - p.first_lba) * t.sector_size,
    );
    let from = File::open(&isc).with_context(|| format!("open {}", isc.display()))?;
    ensure!(
        from.metadata()?.len() == len,
        "{EACS_ISC} is not the size of the disk's first partition"
    );
    let (mut was, mut now) = (vec![0u8; 1 << 20], vec![0u8; 1 << 20]);
    let mut done = 0;
    while done < len {
        let n = was
            .len()
            .min(usize::try_from(len - done).unwrap_or(usize::MAX));
        from.read_exact_at(&mut was[..n], done)?;
        disk.read_exact_at(&mut now[..n], at + done)?;
        if was[..n] != now[..n] {
            disk.write_all_at(&was[..n], at + done)
                .context("write the iBoot system container back")?;
        }
        done += n as u64;
    }
    disk.sync_all().context("flush the disk")?;
    put_aux(dir, &a)?;
    if let Some(path) = left {
        std::fs::write(&again, format!("{boots_left_it}\n"))
            .with_context(|| format!("write {}", again.display()))?;
        bail!(
            "macOS's first boot made its Data volume but left the request for it on Preboot \
             ({path}), so the next boot makes it again (try {boots_left_it} of \
             {EACS_MAX_TRIES}): the VM is ready for that boot, so boot it once more, until macOS \
             has made its Data volume and reset, then finish again"
        );
    }
    for f in [&isc, &pre_aux] {
        std::fs::remove_file(f).with_context(|| format!("remove {}", f.display()))?;
    }
    for f in [dir.join(EACS_DISK), dir.join(EACS_TRIES), again] {
        if f.exists() {
            std::fs::remove_file(&f).with_context(|| format!("remove {}", f.display()))?;
        }
    }
    Ok(())
}

/// Where the VM's first boot left EACS's request ([`plan::EACS_COOKIE`]) under the volume
/// group's directory in the main container's Preboot, its path there; `None` where it is gone.
/// `mobile_obliterator` deletes the group's directory there item by item, the request's `var`
/// among them, but stops at the first item it can't delete: a 27.2.1 (26B131) first boot under
/// TCG on an x86-64 Linux host failed to delete `PreLoginData`, which the boot had made ("Operation
/// not permitted"), left `var`, `Library` and `System`, and still made the Data volume and reset.
/// The next boot ran EACS again from the request, deleting the macOS LocalPolicy [`finish_eacs`]
/// had put back; that boot's deletion of `PreLoginData` succeeded **[measured]**.
///
/// # Errors
///
/// The disk's main container, its System or Preboot volume, or a record on the path fails to
/// read or check.
fn eacs_request_left(disk: &Path) -> Result<Option<String>> {
    let f = File::open(disk).with_context(|| format!("open {}", disk.display()))?;
    let c = reims_apfs::open(Arc::new(f)).context("open the disk's main container")?;
    let group = c
        .system_volume()
        .context("find the main container's System volume")?
        .sb
        .volume_group_id;
    let path = format!(
        "{}/{}",
        Uuid::from_bytes(group).to_string().to_uppercase(),
        plan::EACS_COOKIE
    );
    let volumes = c.volumes().context("read the main container's volumes")?;
    let preboot = volumes
        .iter()
        .find(|v| v.role() == reims_apfs::ondisk::apfs::ROLE_PREBOOT)
        .context("the main container has no Preboot volume")?;
    match preboot.lookup(&path) {
        Ok(e) if e.is_file() => Ok(Some(path)),
        // A component that is not there, or not a directory: no request.
        Ok(_) | Err(reims_apfs::Error::Invalid(_)) => Ok(None),
        Err(e) => Err(e).with_context(|| format!("look for {path} on Preboot")),
    }
}

/// After a first boot whose EACS failed: puts the VM back as the restore left it, the disk from
/// [`EACS_DISK`] and the auxiliary storage from [`EACS_AUX`], for another first boot, counts the
/// failed boot in [`EACS_TRIES`] and starts [`EACS_AGAIN`]'s count over; after
/// [`EACS_MAX_TRIES`] failed boots it leaves the VM as it is. Either way it returns an error that
/// says which, and what to do next.
fn start_again(dir: &Path) -> Result<()> {
    let tries = dir.join(EACS_TRIES);
    let failed = std::fs::read_to_string(&tries)
        .ok()
        .and_then(|s| s.trim().parse::<u32>().ok())
        .unwrap_or(0)
        + 1;
    ensure!(
        failed < EACS_MAX_TRIES,
        "macOS's first boot failed to make its Data volume in all {EACS_MAX_TRIES} tries (its \
         installer asked for recoveryOS each time): restore the VM again"
    );
    let pre = dir.join(EACS_DISK);
    ensure!(
        pre.is_file(),
        "macOS's first boot failed to make its Data volume (its installer asked for recoveryOS), \
         and {} holds no copy of the restored disk to start again from: restore the VM again",
        dir.display()
    );
    let part = dir.join(format!("{DISK}.part"));
    if part.exists() {
        std::fs::remove_file(&part).with_context(|| format!("remove {}", part.display()))?;
    }
    if !clone_file(&pre, &part) {
        let f = File::open(&pre).with_context(|| format!("open {}", pre.display()))?;
        copy_sparse(&f, 0, f.metadata()?.len(), &part, 0)?;
    }
    OpenOptions::new()
        .write(true)
        .open(&part)
        .and_then(|f| f.sync_all())
        .with_context(|| format!("flush {}", part.display()))?;
    std::fs::rename(&part, dir.join(DISK)).context("move the restored disk back into place")?;
    let restored = std::fs::read(dir.join(EACS_AUX))
        .with_context(|| format!("read {}", dir.join(EACS_AUX).display()))?;
    put_aux(dir, &restored)?;
    // The disk is the restore's again, so no boot since has left EACS's request on it: the count
    // of those starts over.
    let again = dir.join(EACS_AGAIN);
    if again.exists() {
        std::fs::remove_file(&again).with_context(|| format!("remove {}", again.display()))?;
    }
    std::fs::write(&tries, format!("{failed}\n"))
        .with_context(|| format!("write {}", tries.display()))?;
    bail!(
        "macOS's first boot failed to make its Data volume (its installer asked for recoveryOS; \
         try {failed} of {EACS_MAX_TRIES}): the VM is back as the restore left it, so boot it \
         once more, until macOS has made its Data volume and reset, then finish again"
    )
}

/// Writes the auxiliary storage `trimmed` as `aux.img.trimmed` and, behind VZ's header, as
/// `aux.img`, each under a temporary name first.
fn put_aux(dir: &Path, trimmed: &[u8]) -> Result<()> {
    let mut h = aux::vz_header();
    h.extend_from_slice(trimmed);
    for (name, bytes) in [(AUX_TRIMMED, trimmed), (AUX, &h[..])] {
        let p = dir.join(name);
        let tmp = dir.join(format!("{name}.part"));
        std::fs::write(&tmp, bytes).with_context(|| format!("write {}", tmp.display()))?;
        OpenOptions::new().write(true).open(&tmp)?.sync_all()?;
        std::fs::rename(&tmp, &p).with_context(|| format!("move {} into place", p.display()))?;
    }
    Ok(())
}

/// Virtualization.framework's machine identifier: `{ECID: n}`.
fn machine_identifier(ecid: u64) -> Value {
    let mut d = Dictionary::new();
    d.insert("ECID".into(), Value::Integer(ecid.into()));
    Value::Dictionary(d)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir() -> PathBuf {
        let mut b = [0u8; 6];
        getrandom::fill(&mut b).unwrap();
        let hex: String = b.iter().map(|x| format!("{x:02x}")).collect();
        let p = std::env::temp_dir().join(format!("reims-restore-test-{hex}"));
        std::fs::create_dir(&p).unwrap();
        p
    }

    #[test]
    fn a_finished_restore_leaves_vzs_files() {
        let d = temp_dir();
        let f = Files::new(&d);
        f.make(1 << 20).unwrap();
        std::fs::write(f.part(AUX_TRIMMED), b"nvram").unwrap();
        std::fs::write(f.part(EACS_ISC), b"isc").unwrap();
        std::fs::write(f.part(EACS_AUX), b"aux").unwrap();
        std::fs::write(f.part(EACS_DISK), b"disk").unwrap();
        f.finish(0x1234_5678_9abc_def0, b"070701 a bundle").unwrap();
        assert_eq!(std::fs::read(d.join(CONFIG)).unwrap(), b"070701 a bundle");
        for n in [
            DISK,
            AUX,
            AUX_TRIMMED,
            CONFIG,
            EACS_ISC,
            EACS_AUX,
            EACS_DISK,
            MACHINE_IDENTIFIER,
        ] {
            assert!(d.join(n).is_file(), "{n}");
            assert!(!f.part(n).exists(), "{n}.part");
        }
        assert_eq!(std::fs::metadata(d.join(DISK)).unwrap().len(), 1 << 20);
        let aux = std::fs::read(d.join(AUX)).unwrap();
        assert_eq!(&aux[..aux::HEADER_LEN], &aux::vz_header()[..]);
        assert_eq!(&aux[aux::HEADER_LEN..], b"nvram");
        let id = Value::from_file(d.join(MACHINE_IDENTIFIER)).unwrap();
        let ecid = id
            .as_dictionary()
            .and_then(|d| d.get("ECID"))
            .and_then(Value::as_unsigned_integer);
        assert_eq!(ecid, Some(0x1234_5678_9abc_def0));
        assert!(check_dir(&d).is_err());
        std::fs::remove_dir_all(&d).unwrap();
    }

    fn write_at(p: &Path, at: u64, b: &[u8]) {
        use reims_apfs::file_at::FileAt as _;
        OpenOptions::new()
            .write(true)
            .open(p)
            .unwrap()
            .write_all_at(b, at)
            .unwrap();
    }

    fn read_at(p: &Path, at: u64, n: usize) -> Vec<u8> {
        use reims_apfs::file_at::FileAt as _;
        let mut b = vec![0u8; n];
        File::open(p).unwrap().read_exact_at(&mut b, at).unwrap();
        b
    }

    /// A volume of a container the tests form: its name, role, volume group (zero for none) and
    /// whether it is the group's System volume, and its tree: each path with `None` for a
    /// directory, or a file's bytes.
    struct Vol {
        name: &'static str,
        role: u16,
        group: Uuid,
        system: bool,
        items: Vec<(String, Option<Vec<u8>>)>,
    }

    /// Forms a container of `vols` over `part` of `disk`, and writes each file's bytes where the
    /// container places them.
    fn write_container(disk: &Path, part: &crate::gpt::Partition, vols: Vec<Vol>) {
        use reims_apfs::write::{self as w, fsbuild};
        let mut files = Vec::new();
        let defs: Vec<_> = vols
            .iter()
            .enumerate()
            .map(|(i, v)| {
                let items: Vec<fsbuild::Item> = v
                    .items
                    .iter()
                    .map(|(path, bytes)| fsbuild::Item {
                        path: path.clone(),
                        kind: match bytes {
                            None => fsbuild::Kind::Dir,
                            Some(b) => fsbuild::Kind::File {
                                len: b.len() as u64,
                            },
                        },
                        mode: 0o755,
                        uid: 0,
                        gid: 0,
                        bsd_flags: 0,
                        xattrs: Vec::new(),
                    })
                    .collect();
                let built = fsbuild::build(&items, true, w::FORMAT_TIME).unwrap();
                files.push(
                    built
                        .stream_items
                        .iter()
                        .map(|k| v.items[*k].1.clone().unwrap())
                        .collect::<Vec<_>>(),
                );
                let mut def = w::VolumeDef::of(v.name, [i as u8 + 1; 16], v.role, built);
                def.system = v.system;
                def.group = *v.group.as_bytes();
                def
            })
            .collect();
        let block = w::geometry::BLOCK_SIZE;
        let formed = w::container(
            part.len() / block,
            [9; 16],
            w::FORMAT_TIME,
            w::key_os_version("26B131").unwrap(),
            defs,
        )
        .unwrap();
        let base = part.offset();
        for (addr, b) in &formed.blocks {
            write_at(disk, base + addr * block, b);
        }
        for (firsts, bytes) in formed.stream_blocks.iter().zip(&files) {
            for (first, b) in firsts.iter().zip(bytes) {
                write_at(disk, base + first * block, b);
            }
        }
    }

    /// The restore's macOS LocalPolicy's path in iSCPreboot, for NVRAM `n`.
    fn policy_path(n: &Nvram) -> String {
        format!(
            "{}/LocalPolicy/{}",
            n.group.to_string().to_uppercase(),
            policy::file_name(n.local_policy_nonce(), policy::Kind::MacOs)
        )
    }

    /// An iBoot system container of the tests' own at `t`'s first partition of `disk`: its
    /// iSCPreboot holds the volume group's macOS LocalPolicy for NVRAM `n`, as the restore writes
    /// it, where `policy`; where not, no directory of the group, as a 27.2.1 first boot's EACS
    /// leaves it **[measured]**.
    fn write_isc(disk: &Path, t: &Table, n: &Nvram, policy: bool) {
        use reims_apfs::ondisk::apfs::ROLE_PREBOOT;
        let g = n.group.to_string().to_uppercase();
        let items = if policy {
            vec![
                (g.clone(), None),
                (format!("{g}/LocalPolicy"), None),
                (policy_path(n), Some(b"the restore's policy".to_vec())),
            ]
        } else {
            Vec::new()
        };
        write_container(
            disk,
            t.isc(),
            vec![Vol {
                name: "iSCPreboot",
                role: ROLE_PREBOOT,
                group: Uuid::nil(),
                system: false,
                items,
            }],
        );
    }

    /// A main container of the tests' own at `t`'s main partition of `disk`: a System volume in
    /// volume group `group`, a Preboot volume holding the group's `var/db`, with EACS's request in
    /// it where `request`, and the group's Data volume where `data`.
    fn write_main(disk: &Path, t: &Table, group: Uuid, request: bool, data: bool) {
        use reims_apfs::ondisk::apfs::{ROLE_DATA, ROLE_PREBOOT, ROLE_SYSTEM};
        let g = group.to_string().to_uppercase();
        let mut preboot = vec![
            (g.clone(), None),
            (format!("{g}/var"), None),
            (format!("{g}/var/db"), None),
        ];
        if request {
            preboot.push((
                format!("{g}/{}", plan::EACS_COOKIE),
                Some(plan::eacs_cookie(group, t.main().guid).to_vec()),
            ));
        }
        let mut vols = vec![
            Vol {
                name: "Macintosh HD",
                role: ROLE_SYSTEM,
                group,
                system: true,
                items: Vec::new(),
            },
            Vol {
                name: "Preboot",
                role: ROLE_PREBOOT,
                group: Uuid::nil(),
                system: false,
                items: preboot,
            },
        ];
        if data {
            vols.push(Vol {
                name: "Macintosh HD - Data",
                role: ROLE_DATA,
                group,
                system: false,
                items: Vec::new(),
            });
        }
        write_container(disk, t.main(), vols);
    }

    /// The CRC-32 of `len` bytes of `p` at `at`.
    fn crc_at(p: &Path, at: u64, len: u64) -> u32 {
        use reims_apfs::file_at::FileAt as _;
        let f = File::open(p).unwrap();
        let mut h = crc32fast::Hasher::new();
        let mut buf = vec![0u8; 1 << 20];
        let mut done = 0;
        while done < len {
            let n = buf.len().min(usize::try_from(len - done).unwrap_or(usize::MAX));
            f.read_exact_at(&mut buf[..n], at + done).unwrap();
            h.update(&buf[..n]);
            done += n as u64;
        }
        h.finalize()
    }

    /// The CRC-32 of the disk's iBoot system container's partition in `d`.
    fn isc_crc(d: &Path, t: &Table) -> u32 {
        crc_at(&d.join(DISK), t.isc().offset(), t.isc().len())
    }

    /// A finished restore for EACS, of the tests' own containers: the disk's table, an iBoot
    /// system container holding the macOS LocalPolicy, a main container holding EACS's request,
    /// and the auxiliary storage.
    fn restored_for_eacs() -> (PathBuf, Table, Nvram, Vec<u8>) {
        let d = temp_dir();
        let table = Table::layout(MIN_DISK).unwrap();
        let f = Files::new(&d);
        f.make(MIN_DISK).unwrap();
        table
            .write(&mut OpenOptions::new().write(true).open(f.part(DISK)).unwrap())
            .unwrap();
        let n = Nvram {
            policy_nonces: [
                [0x11; 16], [0x22; 16], [3; 16], [4; 16], [5; 16], [6; 16], [7; 16],
            ],
            container: table.main().guid,
            group: Uuid::from_u128(0xbf30_4653),
        };
        write_isc(&f.part(DISK), &table, &n, true);
        write_main(&f.part(DISK), &table, n.group, true, false);
        let a = aux::trimmed(&n, b"a ticket of the tests' own").unwrap();
        std::fs::write(f.part(AUX_TRIMMED), &a).unwrap();
        f.keep_for_eacs(&table).unwrap();
        f.finish(7, b"a bundle").unwrap();
        (d, table, n, a)
    }

    /// The guest's auxiliary storage after a boot: NVRAM's policy nonces not the restore's, and
    /// `entries` entries counted in the ean storage (1, the restore's `aptk`, before the
    /// keystore makes its keys).
    fn guest_aux(d: &Path, n: &Nvram, entries: u32) {
        let mut other = n.clone();
        other.policy_nonces[1] = [0x99; 16];
        let mut a = aux::trimmed(&other, b"a ticket of the tests' own").unwrap();
        let e = &mut a[aux::EAN_AT..aux::EAN_AT + 0x1000];
        e[8..12].copy_from_slice(&entries.to_le_bytes());
        let crc = crc32fast::hash(&e[..0xffc]);
        e[0xffc..].copy_from_slice(&crc.to_le_bytes());
        std::fs::write(d.join(AUX_TRIMMED), &a).unwrap();
    }

    /// What a guest's EACS boot leaves, as far as finishing reads it: the iBoot system container
    /// without the group's directory, the main container with the group's Data volume and
    /// without EACS's request, the keystore's entries counted in the ean storage, and NVRAM's
    /// policy nonces not the restore's.
    fn boot_by_eacs(d: &Path, t: &Table, n: &Nvram) {
        let disk = d.join(DISK);
        write_isc(&disk, t, n, false);
        write_main(&disk, t, n.group, false, true);
        guest_aux(d, n, 3);
    }

    #[test]
    fn a_restore_for_eacs_keeps_what_finishing_puts_back() {
        let (d, t, _, a) = restored_for_eacs();
        for n in [
            DISK,
            AUX,
            AUX_TRIMMED,
            MACHINE_IDENTIFIER,
            EACS_ISC,
            EACS_AUX,
        ] {
            assert!(d.join(n).is_file(), "{n}");
        }
        let isc = std::fs::metadata(d.join(EACS_ISC)).unwrap();
        assert_eq!(isc.len(), t.isc().len());
        assert_eq!(crc_at(&d.join(EACS_ISC), 0, isc.len()), isc_crc(&d, &t));
        assert_eq!(std::fs::read(d.join(EACS_AUX)).unwrap(), a);
        assert!(check_dir(&d).is_err());
        std::fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn finishing_eacs_puts_the_restores_isc_and_nonces_back() {
        let (d, t, n, _) = restored_for_eacs();
        let restored_isc = isc_crc(&d, &t);
        boot_by_eacs(&d, &t, &n);
        assert_ne!(isc_crc(&d, &t), restored_isc);
        std::fs::write(d.join(EACS_DISK), b"the restored disk").unwrap();
        std::fs::write(d.join(EACS_TRIES), b"1\n").unwrap();
        std::fs::write(d.join(EACS_AGAIN), b"1\n").unwrap();
        let main = crc_at(&d.join(DISK), t.main().offset(), 0x100_0000);
        finish_eacs(&d).unwrap();
        assert_eq!(isc_crc(&d, &t), restored_isc);
        assert_eq!(
            crc_at(&d.join(DISK), t.main().offset(), 0x100_0000),
            main,
            "the main container stays as the guest left it"
        );
        let a = std::fs::read(d.join(AUX_TRIMMED)).unwrap();
        assert_eq!(
            aux::ean_entries(&a[aux::EAN_AT..]),
            Some(3),
            "the guest's keys stay"
        );
        for i in 0..2 {
            let at = aux::NVRAM_AT + i * 0x8_0000;
            let parts = aux::read_bank(&a[at..at + 0x8_0000]).unwrap();
            let system = &parts.iter().find(|(p, _)| p == "system").unwrap().1;
            let nonces = &system
                .iter()
                .find(|(k, _)| k == "boop-storage-nonces")
                .unwrap()
                .1;
            assert_eq!(nonces, &n.policy_nonces.concat());
        }
        let vz = std::fs::read(d.join(AUX)).unwrap();
        assert_eq!(&vz[..aux::HEADER_LEN], &aux::vz_header()[..]);
        assert_eq!(&vz[aux::HEADER_LEN..], &a[..]);
        for f in [EACS_ISC, EACS_AUX, EACS_DISK, EACS_TRIES, EACS_AGAIN] {
            assert!(!d.join(f).exists(), "{f} is left");
        }
        assert!(finish_eacs(&d).is_err(), "nothing left to finish");
        std::fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn finishing_eacs_waits_for_the_guests_keys() {
        let (d, t, _, a) = restored_for_eacs();
        let restored_isc = isc_crc(&d, &t);
        let e = finish_eacs(&d).unwrap_err().to_string();
        assert!(e.contains("hasn't made its keys"), "{e}");
        assert_eq!(std::fs::read(d.join(AUX_TRIMMED)).unwrap(), a);
        assert_eq!(isc_crc(&d, &t), restored_isc);
        assert!(d.join(EACS_ISC).exists() && d.join(EACS_AUX).exists());
        std::fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn finishing_eacs_refuses_after_a_failed_first_boot() {
        let (d, t, n, _) = restored_for_eacs();
        boot_by_eacs(&d, &t, &n);
        let mut a = std::fs::read(d.join(AUX_TRIMMED)).unwrap();
        aux::add_system_entry(&mut a, 0, "recovery-boot-mode", b"the guest's");
        std::fs::write(d.join(AUX_TRIMMED), &a).unwrap();
        let main = crc_at(&d.join(DISK), t.main().offset(), 0x100_0000);
        let e = finish_eacs(&d).unwrap_err().to_string();
        assert!(e.contains("failed to make its Data volume"), "{e}");
        assert_eq!(
            std::fs::read(d.join(AUX_TRIMMED)).unwrap(),
            a,
            "left as it is"
        );
        assert_eq!(crc_at(&d.join(DISK), t.main().offset(), 0x100_0000), main);
        assert!(d.join(EACS_ISC).exists() && d.join(EACS_AUX).exists());
        std::fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn a_restore_for_eacs_leaves_its_request_on_preboot() {
        let (d, t, n, _) = restored_for_eacs();
        let path = format!(
            "{}/{}",
            n.group.to_string().to_uppercase(),
            plan::EACS_COOKIE
        );
        assert_eq!(eacs_request_left(&d.join(DISK)).unwrap(), Some(path));
        boot_by_eacs(&d, &t, &n);
        assert_eq!(eacs_request_left(&d.join(DISK)).unwrap(), None);
        std::fs::remove_dir_all(&d).unwrap();
    }

    /// A first boot that made the Data volume but left EACS's request on Preboot, as a 27.2.1
    /// first boot under TCG did when it failed to delete `PreLoginData` **[measured]**: finishing
    /// puts the restore's iSC and nonces back for one more first boot, keeps the copies, and
    /// finishes after a boot that removes the request.
    #[test]
    fn finishing_eacs_after_a_boot_that_left_its_request_readies_another() {
        let (d, t, n, _) = restored_for_eacs();
        let restored_isc = isc_crc(&d, &t);
        std::fs::write(d.join(EACS_DISK), b"the restored disk").unwrap();
        for k in 1..EACS_MAX_TRIES {
            boot_by_eacs(&d, &t, &n);
            write_main(&d.join(DISK), &t, n.group, true, true);
            let e = finish_eacs(&d).unwrap_err().to_string();
            assert!(e.contains("left the request for it on Preboot"), "{e}");
            assert!(e.contains(&format!("try {k} of {EACS_MAX_TRIES}")), "{e}");
            assert_eq!(isc_crc(&d, &t), restored_isc);
            let a = std::fs::read(d.join(AUX_TRIMMED)).unwrap();
            assert_eq!(aux::ean_entries(&a[aux::EAN_AT..]), Some(3));
            let parts = aux::read_bank(&a[aux::NVRAM_AT..aux::NVRAM_AT + 0x8_0000]).unwrap();
            let system = &parts.iter().find(|(p, _)| p == "system").unwrap().1;
            let nonces = &system
                .iter()
                .find(|(k, _)| k == "boop-storage-nonces")
                .unwrap()
                .1;
            assert_eq!(nonces, &n.policy_nonces.concat());
            for f in [EACS_ISC, EACS_AUX, EACS_DISK] {
                assert!(d.join(f).is_file(), "{f} is kept for the next boot");
            }
            assert_eq!(
                std::fs::read_to_string(d.join(EACS_AGAIN)).unwrap(),
                format!("{k}\n")
            );
        }
        boot_by_eacs(&d, &t, &n);
        finish_eacs(&d).unwrap();
        for f in [EACS_ISC, EACS_AUX, EACS_DISK, EACS_AGAIN] {
            assert!(!d.join(f).exists(), "{f} is left");
        }
        std::fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn finishing_eacs_gives_up_when_every_boot_leaves_its_request() {
        let (d, t, n, _) = restored_for_eacs();
        boot_by_eacs(&d, &t, &n);
        write_main(&d.join(DISK), &t, n.group, true, true);
        let guests_isc = isc_crc(&d, &t);
        let k = EACS_MAX_TRIES - 1;
        std::fs::write(d.join(EACS_AGAIN), format!("{k}\n")).unwrap();
        let a = std::fs::read(d.join(AUX_TRIMMED)).unwrap();
        let e = finish_eacs(&d).unwrap_err().to_string();
        assert!(e.contains("restore the VM again"), "{e}");
        assert_eq!(
            std::fs::read(d.join(AUX_TRIMMED)).unwrap(),
            a,
            "left as it is"
        );
        assert_eq!(isc_crc(&d, &t), guests_isc, "left as it is");
        std::fs::remove_dir_all(&d).unwrap();
    }

    /// A first boot cut short (a power-off, a crash) after EACS deleted the restore's macOS
    /// LocalPolicy, or the group's directory on Preboot with its request, and before the
    /// keystore made its keys: no boot can make them now, as each stops in Ambrosia without the
    /// policy or doesn't run EACS without the request, so finishing puts the VM back as the
    /// restore left it for one more first boot, and counts it.
    #[test]
    fn finishing_eacs_after_a_first_boot_cut_short_starts_the_vm_again() {
        for policy_left in [false, true] {
            let (d, t, n, a) = restored_for_eacs();
            std::fs::write(d.join(EACS_DISK), b"the restored disk").unwrap();
            if policy_left {
                write_main(&d.join(DISK), &t, n.group, false, false);
            } else {
                write_isc(&d.join(DISK), &t, &n, false);
            }
            guest_aux(&d, &n, 1);
            let _ = finish_eacs(&d);
            assert_eq!(
                std::fs::read(d.join(DISK)).unwrap(),
                b"the restored disk",
                "policy left: {policy_left}"
            );
            assert_eq!(std::fs::read(d.join(AUX_TRIMMED)).unwrap(), a);
            assert_eq!(
                std::fs::read_to_string(d.join(EACS_TRIES)).unwrap(),
                "1\n"
            );
            for f in [EACS_ISC, EACS_AUX, EACS_DISK] {
                assert!(d.join(f).is_file(), "{f} is kept for the next boot");
            }
            std::fs::remove_dir_all(&d).unwrap();
        }
    }

    /// A first boot cut short after the keystore made its keys and EACS deleted its request,
    /// before it made the Data volume: the VM is not ready, and finishing puts it back as the
    /// restore left it for one more first boot rather than readying a VM with no Data volume.
    #[test]
    fn finishing_eacs_needs_the_data_volume_the_boot_made() {
        let (d, t, n, _) = restored_for_eacs();
        std::fs::write(d.join(EACS_DISK), b"the restored disk").unwrap();
        boot_by_eacs(&d, &t, &n);
        write_main(&d.join(DISK), &t, n.group, false, false);
        let _ = finish_eacs(&d);
        assert_eq!(std::fs::read(d.join(DISK)).unwrap(), b"the restored disk");
        assert_eq!(
            std::fs::read_to_string(d.join(EACS_TRIES)).unwrap(),
            "1\n"
        );
        std::fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn a_restore_keeps_its_disk_to_start_again_from() {
        let d = temp_dir();
        let f = Files::new(&d);
        f.make(1 << 20).unwrap();
        write_at(&f.part(DISK), 0x1000, b"the restored disk");
        f.keep_disk_for_eacs().unwrap();
        let kept = f.part(EACS_DISK);
        assert_eq!(std::fs::metadata(&kept).unwrap().len(), 1 << 20);
        assert_eq!(read_at(&kept, 0x1000, 17), b"the restored disk");
        write_at(&f.part(DISK), 0x1000, b"the guest's bytes");
        assert_eq!(read_at(&kept, 0x1000, 17), b"the restored disk", "a copy");
        f.discard();
        assert_eq!(std::fs::read_dir(&d).unwrap().count(), 0);
        std::fs::remove_dir(&d).unwrap();
    }

    /// Where the file system makes no clone (ext4), the restore keeps its disk as a sparse copy
    /// of the same bytes, on any file system the test runs on.
    #[test]
    fn a_restore_keeps_a_copy_of_its_disk_where_no_clone_is_made() {
        let d = temp_dir();
        let f = Files::new(&d);
        f.make(1 << 20).unwrap();
        write_at(&f.part(DISK), 0x1000, b"the restored disk");
        let copied = f.keep_disk_for_eacs_with(&|_, _| false).unwrap();
        assert!(copied.is_some(), "a copy, not a clone");
        let kept = f.part(EACS_DISK);
        assert_eq!(std::fs::metadata(&kept).unwrap().len(), 1 << 20);
        assert_eq!(read_at(&kept, 0x1000, 17), b"the restored disk");
        f.discard();
        assert_eq!(std::fs::read_dir(&d).unwrap().count(), 0);
        std::fs::remove_dir(&d).unwrap();
    }

    /// Sets a VM of the tests' small files back to after a first boot whose EACS failed: the
    /// guest's disk, and the restore's auxiliary storage with NVRAM asking for recoveryOS.
    fn fail_first_boot(d: &Path, restored: &[u8]) {
        let mut a = restored.to_vec();
        aux::add_system_entry(&mut a, 0, "recovery-boot-mode", b"the guest's");
        std::fs::write(d.join(AUX_TRIMMED), &a).unwrap();
        std::fs::write(d.join(DISK), b"the guest's disk").unwrap();
    }

    /// A VM of the tests' small files whose first boot's EACS failed, with what the restore
    /// kept: the disk, the iBoot system container and the auxiliary storage.
    fn failed_first_boot() -> (PathBuf, Vec<u8>) {
        let d = temp_dir();
        std::fs::write(d.join(EACS_DISK), b"the restored disk").unwrap();
        std::fs::write(d.join(EACS_ISC), b"isc").unwrap();
        let n = Nvram {
            policy_nonces: [[1; 16]; 7],
            container: Uuid::from_u128(1),
            group: Uuid::from_u128(2),
        };
        let restored = aux::trimmed(&n, b"a ticket of the tests' own").unwrap();
        std::fs::write(d.join(EACS_AUX), &restored).unwrap();
        fail_first_boot(&d, &restored);
        (d, restored)
    }

    #[test]
    fn finishing_eacs_after_a_failed_first_boot_starts_the_vm_again() {
        let (d, restored) = failed_first_boot();
        for t in 1..EACS_MAX_TRIES {
            // A boot before this one left EACS's request, on the disk the restore's replaces.
            std::fs::write(d.join(EACS_AGAIN), b"1\n").unwrap();
            let e = finish_eacs(&d).unwrap_err().to_string();
            assert!(e.contains(&format!("try {t} of {EACS_MAX_TRIES}")), "{e}");
            assert_eq!(std::fs::read(d.join(DISK)).unwrap(), b"the restored disk");
            assert_eq!(std::fs::read(d.join(AUX_TRIMMED)).unwrap(), restored);
            let vz = std::fs::read(d.join(AUX)).unwrap();
            assert_eq!(&vz[..aux::HEADER_LEN], &aux::vz_header()[..]);
            assert_eq!(&vz[aux::HEADER_LEN..], &restored[..]);
            for f in [EACS_DISK, EACS_ISC, EACS_AUX] {
                assert!(d.join(f).is_file(), "{f} is kept for the next try");
            }
            assert!(!d.join(EACS_AGAIN).exists(), "its count starts over");
            fail_first_boot(&d, &restored);
        }
        let e = finish_eacs(&d).unwrap_err().to_string();
        assert!(e.contains(&format!("all {EACS_MAX_TRIES} tries")), "{e}");
        assert_eq!(
            std::fs::read(d.join(DISK)).unwrap(),
            b"the guest's disk",
            "left as it is"
        );
        std::fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn finishing_eacs_after_a_failed_first_boot_needs_the_restored_disk() {
        let (d, _) = failed_first_boot();
        std::fs::remove_file(d.join(EACS_DISK)).unwrap();
        let e = finish_eacs(&d).unwrap_err().to_string();
        assert!(e.contains("no copy of the restored disk"), "{e}");
        assert_eq!(std::fs::read(d.join(DISK)).unwrap(), b"the guest's disk");
        assert!(!d.join(EACS_TRIES).exists());
        std::fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn a_failed_restore_leaves_nothing() {
        let d = temp_dir();
        let f = Files::new(&d);
        f.make(4096).unwrap();
        f.discard();
        assert_eq!(std::fs::read_dir(&d).unwrap().count(), 0);
        check_dir(&d).unwrap();
        std::fs::remove_dir(&d).unwrap();
    }

    #[test]
    fn a_failed_move_leaves_nothing_that_looks_finished() {
        let d = temp_dir();
        let f = Files::new(&d);
        f.make(4096).unwrap();
        // The machine identifier's place is taken by a directory with a file in it.
        std::fs::create_dir(d.join(MACHINE_IDENTIFIER)).unwrap();
        std::fs::write(d.join(MACHINE_IDENTIFIER).join("x"), b"x").unwrap();
        std::fs::write(f.part(EACS_ISC), b"isc").unwrap();
        std::fs::write(f.part(EACS_AUX), b"aux").unwrap();
        assert!(f.finish(1, b"a bundle").is_err());
        for n in [DISK, AUX, AUX_TRIMMED, CONFIG, EACS_ISC, EACS_AUX] {
            assert!(!d.join(n).exists(), "{n} was left in place");
        }
        std::fs::remove_dir_all(d.join(MACHINE_IDENTIFIER)).unwrap();
        f.discard();
        assert_eq!(std::fs::read_dir(&d).unwrap().count(), 0);
        std::fs::remove_dir(&d).unwrap();
    }

    #[test]
    fn a_restore_needs_the_space_it_writes() {
        let d = temp_dir();
        let need = space_needed(10 << 30, 8 << 30);
        assert_eq!(need, (20 << 30) + (64 << 20));
        assert!(check_space(&d, need, need).is_ok());
        let e = check_space(&d, need - 1, need).unwrap_err().to_string();
        assert!(e.contains("20.1 GiB"), "{e}");
        assert!(free_space(&d.join("not/made/yet")).unwrap() > 0);
        std::fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn secrets_bind_nvram_to_the_disk() {
        let t = Table::layout(64 << 30).unwrap();
        let s = Secrets::generate(Some(0xabc), &t).unwrap();
        assert_eq!(s.ecid, 0xabc);
        assert_eq!(s.nvram.container, t.main().guid);
        assert_eq!(s.nonces.sep_nonce, tss::VZ_SEP_NONCE);
        let other = Secrets::generate(None, &t).unwrap();
        assert_ne!(other.nvram.policy_nonces, s.nvram.policy_nonces);
        assert_ne!(other.nonces.ap_nonce, s.nonces.ap_nonce);
    }

    #[test]
    fn a_cancelled_restore_stops_between_steps() {
        let c = AtomicBool::new(false);
        assert!(cancelled(&c).is_ok());
        c.store(true, Ordering::SeqCst);
        assert!(cancelled(&c).is_err());
    }
}
