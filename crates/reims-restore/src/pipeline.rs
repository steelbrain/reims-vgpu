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
use reims_apfs::write::Kept;
use uuid::Uuid;

use crate::aea::AppleKeyService;
use crate::aux::{self, Nvram};
use crate::gpt::Table;
use crate::ipsw::Ipsw;
use crate::manifest::{BuildManifest, VARIANT_ERASE, VARIANT_INSTALL};
use crate::sys::synced;
use crate::tss::{self, ApNonces, ApTicket, LocalPolicyArgs, TssClient};
use crate::{containers, image, img4, own_patches, plan, policy, signed, upgrade};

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
/// Until [`finish_eacs`]: the disk as the restore wrote it, a clone, kept only where the file
/// system makes one, for [`finish_eacs`] to start the VM again from after a first boot whose
/// EACS failed. Where none is kept, such a boot leaves the VM to be restored again.
pub const EACS_DISK: &str = "disk.pre-eacs";
/// Until [`finish_eacs`]: how many first boots failed EACS, or ended before it made the Data
/// volume, and had the VM started again.
pub const EACS_TRIES: &str = "eacs-tries";
/// The first boots a VM gets to make its Data volume by EACS before [`finish_eacs`] gives up.
///
/// EACS's template migration fails by chance: 24 of 33 first boots of one restored disk failed,
/// each started from a clone of it **[measured, 14.6.1, M3 Max under HVF]** (docs/design.md, "The
/// Data volume, by EACS"). At that rate 3 tries leave 4 restores in 10 without a macOS, and 20
/// about 1 in 500. A try costs its boot, some 17 s there, as the restored disk comes back from a
/// clone.
pub const EACS_MAX_TRIES: u32 = 20;
/// Until [`finish_eacs`]: how many first boots made the Data volume but left EACS's request on
/// Preboot (`Main::request`), each readied for one more first boot.
pub const EACS_AGAIN: &str = "eacs-again";
/// The first boots that may leave EACS's request on Preboot before [`finish_eacs`] gives up.
pub const EACS_MAX_AGAIN: u32 = 3;

/// The auxiliary storage's size as QEMU attaches it.
const AUX_SIZE: u64 = aux::SIZE as u64;

/// The smallest disk a restore makes. A restored system takes 25.1 GiB of 27.2.1's 64 GiB disk
/// (Virtualization.framework) **\[measured\]**; below 32 GiB the system has little room to run in.
pub const MIN_DISK: u64 = 32 << 30;

/// The largest disk a restore makes, in whole GiB. A larger one's main container has more
/// chunk-info blocks than a space manager of one block lists, and reims-apfs writes one
/// (`write/space.rs`).
pub const MAX_DISK: u64 = 2840 << 30;

/// Refuses a disk of `size` bytes below [`MIN_DISK`] or above [`MAX_DISK`]: for a restore, and for
/// a caller to ask before it downloads an IPSW.
pub fn check_disk(size: u64) -> Result<()> {
    ensure!(
        size >= MIN_DISK,
        "a {} disk is too small for macOS: give it at least {}",
        given(size),
        given(MIN_DISK)
    );
    ensure!(
        size <= MAX_DISK,
        "a {} disk is too large: the largest disk an arm64 VM can be made with is {}",
        given(size),
        given(MAX_DISK)
    );
    Ok(())
}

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
    restore(r, None, events, cancel)
}

/// [`run`], and with `old` an upgrade: the restore of another macOS around `old`'s Data volume,
/// into a clone of its disk ([`crate::upgrade`]).
pub(crate) fn restore(
    r: &Restore,
    old: Option<&upgrade::Old>,
    events: &mut dyn FnMut(Event),
    cancel: &AtomicBool,
) -> Result<Restored> {
    let step = |events: &mut dyn FnMut(Event), s: &str| events(Event::Step(s.to_owned()));

    step(events, "Reading the IPSW");
    let ipsw = Ipsw::open(&r.ipsw)?;
    let bm = BuildManifest::parse(&ipsw.read("BuildManifest.plist")?)
        .with_context(|| format!("read {}'s BuildManifest.plist", r.ipsw.display()))?;
    let version = bm.product_version()?.to_owned();
    let build = bm.build_version()?.to_owned();
    if let Some(untried) = crate::releases::check_display(&version)? {
        events(Event::Note(untried));
    }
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
    events(Event::Note(match old {
        None => "macOS makes its Data volume at its first boot: the restore leaves it out".into(),
        Some(o) => format!("the VM's Data volume stays: {} blocks", o.blocks()),
    }));

    check_dir(&r.dir)?;
    check_disk(r.disk_size)?;
    let (table, secrets) = match old {
        Some(o) => (o.table.clone(), o.secrets()?),
        None => {
            let table = Table::layout(r.disk_size)?;
            let secrets = Secrets::generate(r.ecid, &table)?;
            (table, secrets)
        }
    };
    cancelled(cancel)?;

    step(events, "Reading the system image");
    let keys = AppleKeyService::default();
    let os = install.path("OS")?;
    let container = image::open_container(&ipsw, os, &keys)?;
    let system = container.system_volume()?;
    let mut images = 0;
    for m in plan::copied_images(&install)? {
        images += ipsw.member(&m)?.size;
    }
    let need = space_needed(
        system.sb.alloc_count * u64::from(container.block_size()),
        images,
    );
    match old {
        None => check_space(&r.dir, free_space(&r.dir)?, need)?,
        Some(_) => check_upgrade_space(&r.dir, free_space(&r.dir)?, need)?,
    }
    cancelled(cancel)?;

    step(events, "Asking Apple to sign the VM's tickets");
    let tss = TssClient::new();
    let explain = |e| signed::explain(e, &version, &build, cancel);
    let boot_manifest: Arc<[u8]> = tss
        .ap_ticket(&install, ApTicket::Boot, secrets.ecid, &secrets.nonces)
        .map_err(explain)?
        .into();
    let sfr_manifest: Arc<[u8]> = tss
        .ap_ticket(&erase, ApTicket::Sfr, secrets.ecid, &secrets.nonces)
        .map_err(explain)?
        .into();
    let cryptex1: Arc<[u8]> = tss
        .cryptex1_ticket(&install, secrets.ecid, &secrets.nonces.ap_nonce)
        .map_err(explain)?
        .into();
    let policy_args = LocalPolicyArgs {
        next_stage: img4::sha384(&sfr_manifest),
        policy_nonce: img4::sha384(secrets.nvram.recovery_policy_nonce()),
        volume: plan::RECOVERY_GROUP,
    };
    let recovery_os_policy = img4::stitch_img4(
        &img4::LPOL_IM4P,
        &tss.local_policy_ticket(&erase, secrets.ecid, &policy_args)?,
    );
    cancelled(cancel)?;

    // The project's chain, built at the guest's lengths, signs the policies, and Ambrosia's
    // bundle swaps it in for the guest's anchors and refuses the guest's local policy nonce
    // updates (crate::anchors, crate::policy_nonce).
    step(events, "Signing the VM's LocalPolicies");
    let (signer, bundle) = {
        let kernel = install.path("KernelCache")?;
        own_patches::of_kernel(&ipsw.read(kernel)?, None)
            .with_context(|| format!("read {kernel}"))?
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
        kek_group: policy::names_kek_group(&version),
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
        ronh: img4::upper_hex(&policy_args.policy_nonce),
        eacs_store: old.is_none().then_some(table.main().guid),
        records: old.map_or_else(Vec::new, |o| o.records.clone()),
    })?;
    cancelled(cancel)?;

    // Its bytes go into the VM as they are, under a seal of the restore's own.
    image::check_stored(
        &ipsw,
        os,
        &mut |done, total| {
            events(Event::Progress {
                what: "Checking the system image".to_owned(),
                done,
                total,
            });
        },
        cancel,
    )?;

    let aux = match old {
        None => aux::trimmed(&secrets.nvram, &sfr_manifest)?,
        Some(o) => aux::upgraded(&o.aux, &sfr_manifest)?,
    };
    step(events, "Making the VM's disks");
    let files = Files::new(&r.dir);
    let made = match old {
        None => files.make(r.disk_size),
        Some(o) => files.make_from(o, need),
    };
    if let Err(e) = made {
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
        cancel,
    };
    let kept = old.map(|o| &o.data.kept);
    let written = write(&files, &table, &aux, &the_plan, kept, src, events, cancel).and_then(
        |()| match old {
            None => files.keep_for_eacs(&table),
            Some(o) => {
                events(Event::Step("Checking the VM's files".to_owned()));
                o.check(&files.part(DISK))
            }
        },
    );
    if old.is_none() && written.is_ok() && !files.keep_disk_for_eacs() {
        events(Event::Note(
            "kept no copy of the restored disk, as this file system makes no clones: a first boot \
             of the VM that fails or is cut short leaves it to be restored again"
                .to_owned(),
        ));
    }
    match written.and_then(|()| files.finish(secrets.ecid, &bundle)) {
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
/// storage `aux` into the restore's files. With `kept`, the disk is an upgraded VM's, and its
/// main container is formed around what `kept` names.
#[allow(clippy::too_many_arguments)]
fn write(
    files: &Files,
    table: &Table,
    aux: &[u8],
    plan: &plan::Plan,
    kept: Option<&Kept>,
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
    for (what, part, volumes, around) in [
        ("Writing the main container", table.main(), &plan.main, kept),
        (
            "Writing the iBoot system container",
            table.isc(),
            &plan.isc,
            None,
        ),
        (
            "Writing the recoveryOS container",
            table.recovery(),
            &plan.recovery,
            None,
        ),
    ] {
        cancelled(cancel)?;
        containers::write_container(&mut disk, what, part, volumes, around, &mut src, events)?;
    }
    events(Event::Step("Flushing the disk".to_owned()));
    synced(&disk).context("flush the disk")?;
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

/// Fails once `cancel` is set: between the steps that don't watch it themselves, and inside the
/// containers' write (containers.rs), which does.
pub(crate) fn cancelled(cancel: &AtomicBool) -> Result<()> {
    ensure!(!cancel.load(Ordering::SeqCst), "the restore was cancelled");
    Ok(())
}

/// What a restore writes beyond the system volume and the images it copies: the plan's own files
/// (86 MB on 14.6.1), the iBoot system container's and the auxiliary storage's copies kept for
/// [`finish_eacs`] and APFS's metadata, with room to spare.
const SLACK: u64 = 2 << 30;

/// The space a restore writes: the system volume as the OS image allocates it (`system` bytes),
/// the images it copies whole (`images` bytes, as the IPSW stores them, which an encrypted
/// archive's plaintext is within), the rest within `SLACK`, and the auxiliary storage twice
/// over (`aux.img.trimmed` and `aux.img`). The disk's own copy for a failed first boot takes
/// nothing: it is a clone where the file system makes one, and not kept where it makes none
/// (`Files::keep_disk_for_eacs`). Every file is written uncompressed.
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

/// Refuses a restore into `dir` where `free` (the space free there) is short of `need`
/// ([`space_needed`]), saying how much it needs.
pub fn check_space(dir: &Path, free: u64, need: u64) -> Result<()> {
    ensure!(
        free >= need,
        "the restore needs about {} free in {}, and there are {}: free some space, or restore \
         onto another disk",
        size(need),
        dir.display(),
        size(free)
    );
    Ok(())
}

/// [`check_space`] for an upgrade, whose VM stays where it is.
fn check_upgrade_space(dir: &Path, free: u64, need: u64) -> Result<()> {
    ensure!(
        free >= need,
        "the upgrade needs about {} free in {}, and there are {}: free some space",
        size(need),
        dir.display(),
        size(free)
    );
    Ok(())
}

/// Space on a disk as a person is told it, in the units file managers count in: "6 MB",
/// "1.1 GB".
pub fn size(bytes: u64) -> String {
    if bytes < 1_000_000_000 {
        format!("{} MB", bytes.div_ceil(1_000_000))
    } else {
        format!("{:.1} GB", bytes as f64 / 1e9)
    }
}

/// The size of a disk a person gives, as they give it: "128 GB" is 128 GiB.
fn given(bytes: u64) -> String {
    let n = format!("{:.1}", bytes as f64 / (1u64 << 30) as f64);
    format!("{} GB", n.strip_suffix(".0").unwrap_or(&n))
}

/// Refuses a directory that doesn't exist or already holds a restore's files.
fn check_dir(dir: &Path) -> Result<()> {
    ensure!(
        dir.is_dir(),
        "{} is not a directory: make the VM's directory first",
        dir.display()
    );
    for f in MADE.into_iter().chain([EACS_TRIES, EACS_AGAIN]) {
        ensure!(
            !dir.join(f).exists(),
            "{} already holds {f}: restore into an empty VM directory",
            dir.display()
        );
    }
    Ok(())
}

/// The files a restore leaves in the VM's directory, in the order it moves them into place, the
/// machine identifier last. The disk's clone is there only where the file system makes one
/// (`Files::keep_disk_for_eacs`); the tests' own restores make none, and an upgrade leaves none
/// of the three EACS's.
pub const MADE: [&str; 8] = [
    DISK,
    AUX_TRIMMED,
    AUX,
    CONFIG,
    EACS_ISC,
    EACS_AUX,
    EACS_DISK,
    MACHINE_IDENTIFIER,
];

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
            crate::sys::set_len(&f, size)
                .with_context(|| format!("size {} to {size} bytes", p.display()))?;
        }
        Ok(())
    }

    /// The files of an upgrade of `old`: the disk holds the bytes it keeps ([`upgrade::Old::kept`])
    /// and nothing else, as holes. It is a clone, with the rest punched out of it, where the file
    /// system makes both, and else a copy of those bytes, which must fit beside the `need` bytes
    /// the upgrade writes.
    fn make_from(&self, old: &upgrade::Old, need: u64) -> Result<()> {
        let to = self.part(DISK);
        let (kept, len) = (old.kept(), old.table.sectors * crate::gpt::SECTOR);
        let punched = || {
            let f = OpenOptions::new().write(true).open(&to)?;
            crate::sys::punch(&f, &between(&kept, len), &|| true)
        };
        if !clone_file(&old.disk, &to) || punched().is_err() {
            remove(&to)?;
            let copied: u64 = kept.iter().map(|(a, b)| b - a).sum();
            check_upgrade_space(&self.dir, free_space(&self.dir)?, need + copied)?;
            let from =
                File::open(&old.disk).with_context(|| format!("open {}", old.disk.display()))?;
            copy_ranges(&from, len, &kept, &to)?;
        }
        let p = self.part(AUX_TRIMMED);
        (File::create(&p).and_then(|f| crate::sys::set_len(&f, AUX_SIZE)))
            .with_context(|| format!("make {}", p.display()))
    }

    /// Keeps the iBoot system container's partition of the disk and the auxiliary storage as
    /// written, for [`finish_eacs`].
    fn keep_for_eacs(&self, table: &Table) -> Result<()> {
        let disk = File::open(self.part(DISK)).context("open the disk")?;
        let isc = table.isc();
        copy_sparse(&disk, isc.offset(), isc.len(), &self.part(EACS_ISC))?;
        let aux = File::open(self.part(AUX_TRIMMED)).context("open the auxiliary storage")?;
        copy_sparse(&aux, 0, AUX_SIZE, &self.part(EACS_AUX))
    }

    /// Keeps the disk as written for [`finish_eacs`] to start the VM again from, as a clone,
    /// which takes no space, where the file system makes one. Where it makes none, it keeps
    /// nothing: a copy would write the disk's every byte again for a rollback that readied no
    /// recorded first boot (docs/design.md, "The Data volume, by EACS"), and a first boot that
    /// fails then leaves the VM to be restored again ([`start_again`]). Returns whether it kept
    /// the clone.
    fn keep_disk_for_eacs(&self) -> bool {
        self.keep_disk_for_eacs_with(&clone_file)
    }

    /// [`Files::keep_disk_for_eacs`], making the clone with `clone`, whose refusal, for any
    /// reason, keeps nothing.
    fn keep_disk_for_eacs_with(&self, clone: &dyn Fn(&Path, &Path) -> bool) -> bool {
        clone(&self.part(DISK), &self.part(EACS_DISK))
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
            synced(&out)?;
        }
        let id = self.part(MACHINE_IDENTIFIER);
        machine_identifier(ecid)
            .to_file_binary(&id)
            .with_context(|| format!("write {}", id.display()))?;
        let made = (MADE.into_iter()).filter(|name| {
            ![EACS_ISC, EACS_AUX, EACS_DISK].contains(name) || self.part(name).exists()
        });
        // A failed move takes back those made before it.
        let mut moved = Vec::new();
        for name in made {
            let to = self.dir.join(name);
            if let Err(e) = crate::sys::rename(&self.part(name), &to) {
                for m in moved {
                    let _ = std::fs::remove_file(m);
                }
                return Err(e).with_context(|| format!("move {} into place", to.display()));
            }
            moved.push(to);
        }
        Ok(())
    }

    fn discard(&self) {
        for name in MADE {
            let _ = std::fs::remove_file(self.part(name));
        }
    }
}

/// Removes the file `p`, where there is one.
fn remove(p: &Path) -> Result<()> {
    if p.exists() {
        std::fs::remove_file(p).with_context(|| format!("remove {}", p.display()))?;
    }
    Ok(())
}

/// Makes `to`, a file that does not exist yet, a clone of `from` that shares its blocks
/// ([`crate::sys::clone`]), where the file system makes one. Returns false, leaving no `to`, where
/// it doesn't.
fn clone_file(from: &Path, to: &Path) -> bool {
    let cloned = crate::sys::clone(from, to).is_ok();
    if !cloned {
        let _ = std::fs::remove_file(to);
    }
    cloned
}

/// Copies `len` bytes of `from` at `at` into a new file `to`, writing only the 4 KiB
/// blocks that aren't all zeroes, so the copy stays sparse.
fn copy_sparse(from: &File, at: u64, len: u64, to: &Path) -> Result<()> {
    use reims_apfs::file_at::FileAt as _;
    let out = File::create(to).with_context(|| format!("make {}", to.display()))?;
    crate::sys::set_len(&out, len)?;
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
                out.write_all_at(b, done + (i * 4096) as u64)
                    .with_context(|| format!("write {}", to.display()))?;
            }
        }
        done += n as u64;
    }
    synced(&out)?;
    Ok(())
}

/// What of `len` bytes lies between `ranges`, which are in order and apart, before the first and
/// after the last: each from its first byte to the one past its last, as `ranges` are.
fn between(ranges: &[(u64, u64)], len: u64) -> Vec<(u64, u64)> {
    let starts = std::iter::once(0).chain(ranges.iter().map(|r| r.1));
    let ends = ranges.iter().map(|r| r.0).chain([len]);
    starts.zip(ends).filter(|(a, b)| a < b).collect()
}

/// Copies `ranges` of `from` into a new file `to` of `len` bytes, each where it was, and leaves the
/// rest of it holes.
fn copy_ranges(from: &File, len: u64, ranges: &[(u64, u64)], to: &Path) -> Result<()> {
    use reims_apfs::file_at::FileAt as _;
    let out = File::create(to).with_context(|| format!("make {}", to.display()))?;
    crate::sys::set_len(&out, len)?;
    let mut buf = vec![0u8; 1 << 20];
    for &(mut at, end) in ranges {
        while at < end {
            let n = buf
                .len()
                .min(usize::try_from(end - at).unwrap_or(usize::MAX));
            from.read_exact_at(&mut buf[..n], at)
                .with_context(|| format!("read {n} bytes at {at}"))?;
            out.write_all_at(&buf[..n], at)
                .with_context(|| format!("write {}", to.display()))?;
            at += n as u64;
        }
    }
    Ok(())
}

/// What [`finish_eacs`] made of the VM's first boot, and what its next boot is.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Finish {
    /// The VM is ready: macOS's first boot made its Data volume, and the VM's next boot unlocks
    /// it. The restore's copies are gone.
    Ready,
    /// The VM's first boot is still to run: no boot has made the keystore's keys, and EACS's
    /// request and the restore's macOS LocalPolicy are where the restore left them
    /// (`first_boot_left`). Nothing was changed.
    FirstBootLeft,
    /// A first boot ended without readying the VM, which is readied for one more first boot: what
    /// that boot did and what was put back, as a sentence.
    BootAgain(String),
}

/// Why [`finish_eacs`] gives up on a VM: no number of first boots readies it, and the sentence
/// says what the user does next. The errors it returns carry one where it gives up, which
/// `anyhow::Error::downcast_ref` finds.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GiveUp(pub String);

impl std::fmt::Display for GiveUp {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for GiveUp {}

/// Readies a VM whose restore left its Data volume to EACS, after a boot of it, for what it
/// needs next ([`Finish`]):
/// - After a first boot that made the Data volume and reset, it puts the iBoot system container
///   back as the restore wrote it (EACS deleted the macOS LocalPolicy, which only the restore can
///   sign) and the policy nonces back into NVRAM ([`aux::put_back_policy_entries`]), keeping what
///   the guest wrote in the auxiliary storage, its keys in the ean storage among it; then removes
///   the copies: [`Finish::Ready`].
/// - Before any boot has made the keystore's keys, with EACS's request and the restore's policy
///   where the restore left them, it changes nothing: [`Finish::FirstBootLeft`].
/// - After a first boot whose EACS failed ([`aux::recovery_boot_mode`]), or one that was cut
///   short, which left the request or the policy gone without the keys, or the keys and no
///   request without the Data volume, or, as `cut_short` says, one the guest did not end itself,
///   it starts the VM again from the restore's copies
///   (`start_again`), where the restore kept its disk's clone; where it kept none, it gives up.
/// - After one that made the Data volume but left EACS's request on Preboot (`Main::request`),
///   which would have the next boot run EACS again and delete what this puts back, it puts the
///   same back but keeps the copies and counts the boot in [`EACS_AGAIN`].
/// - After one that ended with the request left and no Data volume, though the keystore had made
///   its keys (a power-off, or the crash of the program that runs EACS), it puts the same back,
///   keeps the copies too and counts the boot in [`EACS_TRIES`].
///
/// `cut_short` is what the VM's runner knows of that boot, and the disk doesn't say: that something
/// other than the guest's own reset ended it. EACS makes the Data volume and deletes its request
/// before it fills the volume from its template, which took more than two and a half minutes on
/// 27.3.1 under TCG **\[measured\]**, and the guest resets the VM once that is done; a boot cut off
/// meanwhile leaves the same as one that ended well, but for the volume's files.
///
/// Each readies one more first boot ([`Finish::BootAgain`]), up to [`EACS_MAX_AGAIN`] first boots
/// that made the Data volume and left the request and [`EACS_MAX_TRIES`] of the others, after
/// which it leaves the VM as it is and gives up ([`GiveUp`]). A run cut short can run again.
pub fn finish_eacs(dir: &Path, cut_short: bool) -> Result<Finish> {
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
        return start_again(dir, Again::Failed);
    }
    let restored =
        std::fs::read(&pre_aux).with_context(|| format!("read {}", pre_aux.display()))?;
    let disk_path = dir.join(DISK);
    if !aux::ean_entries(&a[aux::EAN_AT..]).is_some_and(|n| n > 1) {
        return if first_boot_left(&disk_path, &restored) {
            Ok(Finish::FirstBootLeft)
        } else {
            start_again(dir, Again::CutShort)
        };
    }
    let main = Main::read(&disk_path)?;
    if main.request.is_none() && (!main.data || cut_short) {
        return start_again(dir, Again::CutShort);
    }
    // One more first boot where the request is left: the file its boots are counted in, this one's
    // count, and what to say.
    let next = match &main.request {
        Some(path) if main.data => {
            let count = dir.join(EACS_AGAIN);
            let n = count_at(&count) + 1;
            if n >= EACS_MAX_AGAIN {
                return Err(GiveUp(format!(
                    "macOS's first boot made its Data volume but left the request for it on \
                     Preboot ({path}) in all {EACS_MAX_AGAIN} tries, so every boot makes it again: \
                     restore the VM again"
                ))
                .into());
            }
            let why = format!(
                "macOS's first boot made its Data volume but left the request for it on Preboot \
                 ({path}), so the next boot makes it again: the restore's LocalPolicy and policy \
                 nonces are back for that boot (try {} of {EACS_MAX_AGAIN})",
                n + 1
            );
            Some((count, n, why))
        }
        Some(_) => {
            let count = dir.join(EACS_TRIES);
            let n = count_at(&count) + 1;
            if n >= EACS_MAX_TRIES {
                return Err(GiveUp(format!(
                    "macOS's first boot did not make its Data volume in {EACS_MAX_TRIES} tries \
                     (the last ended before it did): restore the VM again"
                ))
                .into());
            }
            let why = format!(
                "macOS's first boot ended before it made its Data volume: starting it again (try \
                 {} of {EACS_MAX_TRIES})",
                n + 1
            );
            Some((count, n, why))
        }
        None => None,
    };
    aux::put_back_policy_entries(&mut a, &restored)?;

    let disk = OpenOptions::new()
        .read(true)
        .write(true)
        .open(&disk_path)
        .context("open the disk")?;
    let (at, len) = isc_range(&disk)?;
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
    synced(&disk).context("flush the disk")?;
    put_aux(dir, &a)?;
    if let Some((count, n, why)) = next {
        crate::sys::put(&count, format!("{n}\n").as_bytes())
            .with_context(|| format!("write {}", count.display()))?;
        return Ok(Finish::BootAgain(why));
    }
    for f in [
        &isc,
        &pre_aux,
        &dir.join(EACS_DISK),
        &dir.join(EACS_TRIES),
        &dir.join(EACS_AGAIN),
    ] {
        remove(f)?;
    }
    Ok(Finish::Ready)
}

/// Where the iBoot system container's partition, the disk's first, lies on `disk`: its offset
/// and length in bytes.
pub(crate) fn isc_range(disk: &dyn reims_apfs::source::ReadAt) -> Result<(u64, u64)> {
    let t = reims_apfs::gpt::read(disk).context("read the disk's partition table")?;
    let p = t
        .partitions
        .iter()
        .find(|p| p.index == 1)
        .context("the disk has no first partition")?;
    Ok(p.byte_range(t.sector_size))
}

/// What a boot left in the disk's main container that [`finish_eacs`] reads.
struct Main {
    /// Where the boot left EACS's request ([`plan::EACS_COOKIE`]) under the volume group's
    /// directory in Preboot, its path there; `None` where it is gone. `mobile_obliterator`
    /// deletes the group's directory there item by item, the request's `var` among them, but
    /// stops at the first item it can't delete: a 27.2.1 (26B131) first boot under TCG on an
    /// x86-64 Linux host failed to delete `PreLoginData`, which the boot had made ("Operation not
    /// permitted"), left `var`, `Library` and `System`, and still made the Data volume and reset.
    /// The next boot ran EACS again from the request, deleting the macOS LocalPolicy
    /// [`finish_eacs`] had put back; that boot's deletion of `PreLoginData` succeeded
    /// **\[measured\]**.
    request: Option<String>,
    /// Whether the container holds a Data volume of the volume group: EACS makes "Macintosh HD -
    /// Data" in it before it resets the VM.
    data: bool,
    /// The volume group, as the System volume records it.
    group: Uuid,
}

impl Main {
    /// Reads `disk`'s main container.
    ///
    /// # Errors
    ///
    /// The container, its System or Preboot volume, or a record on the request's path fails to
    /// read or check.
    fn read(disk: &Path) -> Result<Self> {
        use reims_apfs::ondisk::apfs::{ROLE_DATA, ROLE_PREBOOT};
        let f = File::open(disk).with_context(|| format!("open {}", disk.display()))?;
        let c = reims_apfs::open(Arc::new(f)).context("open the disk's main container")?;
        let group = c
            .system_volume()
            .context("find the main container's System volume")?
            .sb
            .volume_group_id;
        let path = format!("{}/{}", upper(Uuid::from_bytes(group)), plan::EACS_COOKIE);
        let volumes = c.volumes().context("read the main container's volumes")?;
        let preboot = volumes
            .iter()
            .find(|v| v.role() == ROLE_PREBOOT)
            .context("the main container has no Preboot volume")?;
        let request = match preboot.lookup(&path) {
            Ok(e) if e.is_file() => Some(path),
            // A component that is not there, or not a directory: no request.
            Ok(_) | Err(reims_apfs::Error::Invalid(_)) => None,
            Err(e) => return Err(e).with_context(|| format!("look for {path} on Preboot")),
        };
        let data = volumes
            .iter()
            .any(|v| v.role() == ROLE_DATA && v.sb.volume_group_id == group);
        Ok(Self {
            request,
            data,
            group: Uuid::from_bytes(group),
        })
    }
}

/// A UUID as the guest names its directories: upper-case, hyphenated.
pub(crate) fn upper(u: Uuid) -> String {
    u.to_string().to_uppercase()
}

/// Whether the VM's first boot is still to run as the restore left it, though a boot may have
/// begun: EACS's request is on the main container's Preboot, and the restore's macOS LocalPolicy,
/// named for the policy nonce in `restored` (the auxiliary storage as the restore wrote it), is in
/// the iBoot system container's iSCPreboot, where Ambrosia reads it. EACS deletes the policy, and
/// the request with the group's directory in Preboot; a boot cut short between those and the
/// reset leaves a VM that stops in Ambrosia, or a next boot that doesn't make the Data volume.
/// A disk that fails to read, as one a power-off cut mid-write can, is not left as the restore
/// left it either.
fn first_boot_left(disk: &Path, restored: &[u8]) -> bool {
    let read = || -> Result<bool> {
        let main = Main::read(disk)?;
        if main.request.is_none() {
            return Ok(false);
        }
        let nonces = aux::system_value(restored, aux::POLICY_ENTRIES[0])
            .context("the restore's NVRAM holds no policy nonces")?;
        let local: [u8; 16] = nonces
            .get(16..32)
            .and_then(|n| n.try_into().ok())
            .context("the restore's NVRAM holds fewer than two policy nonces")?;
        let name = policy::file_name(&local, policy::Kind::MacOs);
        isc_holds(disk, &format!("{}/LocalPolicy/{name}", upper(main.group)))
    };
    read().unwrap_or(false)
}

/// Whether the iSCPreboot volume of `disk`'s iBoot system container holds a file at `path`.
///
/// # Errors
///
/// The disk's partition table, the container, its Preboot volume, or a record on the path fails
/// to read or check.
fn isc_holds(disk: &Path, path: &str) -> Result<bool> {
    let f = File::open(disk).with_context(|| format!("open {}", disk.display()))?;
    let (at, len) = isc_range(&f)?;
    let c = reims_apfs::Container::open(Arc::new(f), at, len)
        .context("open the disk's iBoot system container")?;
    match isc_preboot(&c)?.lookup(path) {
        Ok(e) => Ok(e.is_file()),
        Err(reims_apfs::Error::Invalid(_)) => Ok(false),
        Err(e) => Err(e).with_context(|| format!("look for {path} on iSCPreboot")),
    }
}

/// The Preboot volume of the iBoot system container `c`.
pub(crate) fn isc_preboot(c: &reims_apfs::Container) -> Result<reims_apfs::Volume<'_>> {
    c.volumes()
        .context("read the iBoot system container's volumes")?
        .into_iter()
        .find(|v| v.role() == reims_apfs::ondisk::apfs::ROLE_PREBOOT)
        .context("the iBoot system container has no Preboot volume")
}

/// The builds whose first boot's EACS fails every time, its template migration asking for
/// recoveryOS: 27.0.1 (26A434), in 5 of 5 first boots **\[measured\]** (docs/design.md, "The Data
/// volume, by EACS"). [`start_again`]'s give-up asks for another release for them.
pub(crate) const ALWAYS_FAILS: &[&str] = &["26A434"];

/// The macOS the restore in `dir` restored, as its copy of the iBoot system container
/// ([`EACS_ISC`]) records it in iSCPreboot's `SFR/current/SystemVersion.plist`, the IPSW's: its
/// version and build. `None` where it can't be read.
fn restored_release(dir: &Path) -> Option<(String, String)> {
    let f = File::open(dir.join(EACS_ISC)).ok()?;
    let len = f.metadata().ok()?.len();
    let c = reims_apfs::Container::open(Arc::new(f), 0, len).ok()?;
    let preboot = isc_preboot(&c).ok()?;
    release_in(&preboot, "SFR/current/SystemVersion.plist")
}

/// The version and build the SystemVersion.plist at `path` of `v` names. `None` where it can't be
/// read.
pub(crate) fn release_in(v: &reims_apfs::Volume<'_>, path: &str) -> Option<(String, String)> {
    let bytes = v.read_file(path).ok()?;
    let v = Value::from_reader(std::io::Cursor::new(bytes)).ok()?;
    let d = v.as_dictionary()?;
    let text = |k: &str| d.get(k).and_then(Value::as_string).map(str::to_owned);
    Some((text("ProductVersion")?, text("ProductBuildVersion")?))
}

/// The count the file at `path` keeps, 0 where there is none.
fn count_at(path: &Path) -> u32 {
    std::fs::read_to_string(path)
        .ok()
        .and_then(|s| s.trim().parse().ok())
        .unwrap_or(0)
}

/// Why [`start_again`] puts the VM back as the restore left it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Again {
    /// The first boot's EACS failed: its template migration asked for recoveryOS
    /// ([`aux::recovery_boot_mode`]).
    Failed,
    /// The first boot was cut short (a power-off, a crash) after EACS began and before the Data
    /// volume was made and filled, as [`finish_eacs`] says.
    CutShort,
}

/// After a first boot whose EACS failed or was cut short: puts the VM back as the restore left
/// it, the disk from [`EACS_DISK`] and the auxiliary storage from [`EACS_AUX`], for another first
/// boot, counts the boot in [`EACS_TRIES`] and starts [`EACS_AGAIN`]'s count over:
/// [`Finish::BootAgain`]. What goes is only what that boot wrote: the guest had not reached Setup
/// Assistant, which comes only after [`Finish::Ready`], so no account or file of the user's is on
/// the disk. After [`EACS_MAX_TRIES`] such boots, or where the restore kept no copy of the disk,
/// it leaves the VM as it is and gives up ([`GiveUp`]).
fn start_again(dir: &Path, why: Again) -> Result<Finish> {
    let tries = dir.join(EACS_TRIES);
    let failed = count_at(&tries) + 1;
    let what = match why {
        Again::Failed => "failed to make its Data volume (its installer asked for recoveryOS)",
        Again::CutShort => "was cut short before its Data volume was ready",
    };
    if failed >= EACS_MAX_TRIES
        && why == Again::Failed
        && let Some((version, build)) = restored_release(dir)
        && ALWAYS_FAILS.contains(&build.as_str())
    {
        return Err(GiveUp(format!(
            "macOS {version} ({build})'s first boot did not make its Data volume in \
             {EACS_MAX_TRIES} tries: its installer asks for recoveryOS at that boot every time, so \
             a restore of {version} again fails the same way: restore the VM from the current \
             release instead"
        ))
        .into());
    }
    if failed >= EACS_MAX_TRIES {
        return Err(GiveUp(format!(
            "macOS's first boot did not make its Data volume in {EACS_MAX_TRIES} tries (the last \
             {what}): restore the VM again"
        ))
        .into());
    }
    let pre = dir.join(EACS_DISK);
    if !pre.is_file() {
        return Err(GiveUp(format!(
            "macOS's first boot {what}, and {} holds no copy of the restored disk to start again \
             from, which a restore keeps only where the file system makes clones: restore the VM \
             again",
            dir.display()
        ))
        .into());
    }
    let part = dir.join(format!("{DISK}.part"));
    remove(&part)?;
    if !clone_file(&pre, &part) {
        let f = File::open(&pre).with_context(|| format!("open {}", pre.display()))?;
        copy_sparse(&f, 0, f.metadata()?.len(), &part)?;
    }
    crate::sys::rename(&part, &dir.join(DISK)).context("move the restored disk back into place")?;
    let restored = std::fs::read(dir.join(EACS_AUX))
        .with_context(|| format!("read {}", dir.join(EACS_AUX).display()))?;
    put_aux(dir, &restored)?;
    // The disk is the restore's again, so no boot since has left EACS's request on it: the count
    // of those starts over.
    remove(&dir.join(EACS_AGAIN))?;
    crate::sys::put(&tries, format!("{failed}\n").as_bytes())
        .with_context(|| format!("write {}", tries.display()))?;
    let next = failed + 1;
    Ok(Finish::BootAgain(match why {
        Again::Failed => format!(
            "macOS did not finish setting up its disk, as happens by chance: starting it again \
             from the restored disk (try {next} of {EACS_MAX_TRIES})"
        ),
        Again::CutShort => format!(
            "macOS's first boot {what}: the VM is back as the restore left it for one more first \
             boot (try {next} of {EACS_MAX_TRIES}), losing only what that boot wrote (its \
             unfinished Data volume and its logs; nothing of yours, since it had not reached \
             Setup Assistant)"
        ),
    }))
}

/// After a first boot whose eraser, the guest's program that runs EACS, crashed before it erased
/// anything, which a reader of its console told: counts the boot in [`EACS_TRIES`], as a boot
/// whose EACS failed is counted, for one more first boot of the disk as it is, and says so in the
/// same words. After [`EACS_MAX_TRIES`] it gives up ([`GiveUp`]).
///
/// # Errors
///
/// The count can't be written, or it gives up.
pub fn eraser_crashed(dir: &Path) -> Result<String> {
    let tries = dir.join(EACS_TRIES);
    let failed = count_at(&tries) + 1;
    if failed >= EACS_MAX_TRIES {
        return Err(GiveUp(format!(
            "macOS's first boot did not make its Data volume in {EACS_MAX_TRIES} tries (the last \
             crashed): restore the VM again"
        ))
        .into());
    }
    crate::sys::put(&tries, format!("{failed}\n").as_bytes())
        .with_context(|| format!("write {}", tries.display()))?;
    Ok(format!(
        "macOS did not finish setting up its disk, as happens by chance: starting it again (try \
         {} of {EACS_MAX_TRIES})",
        failed + 1
    ))
}

/// Writes the auxiliary storage `trimmed` as `aux.img.trimmed` and, behind VZ's header, as
/// `aux.img`, each whole or not at all ([`crate::sys::put`]).
fn put_aux(dir: &Path, trimmed: &[u8]) -> Result<()> {
    let mut h = aux::vz_header();
    h.extend_from_slice(trimmed);
    for (name, bytes) in [(AUX_TRIMMED, trimmed), (AUX, &h[..])] {
        let p = dir.join(name);
        crate::sys::put(&p, bytes).with_context(|| format!("write {}", p.display()))?;
    }
    Ok(())
}

/// Virtualization.framework's machine identifier: `{ECID: n}`.
fn machine_identifier(ecid: u64) -> Value {
    let mut d = Dictionary::new();
    d.insert("ECID".into(), Value::Integer(ecid.into()));
    Value::Dictionary(d)
}

/// A restored VM of the tests' own small containers, at each point of its first boot that
/// [`finish_eacs`] tells apart: for this crate's tests, and for reims-ctl's, which take it with
/// the `testkit` feature.
#[cfg(any(test, feature = "testkit"))]
#[doc(hidden)]
pub mod testkit {
    use super::*;

    /// The length of the tests' own disks, nearly the least that has room for the three
    /// partitions, and less than a restore's ([`MIN_DISK`]): on Windows a copy, and qemu-img, read
    /// all of it, holes too.
    pub const LEN: u64 = 7 << 30;

    /// Writes `b` at `at` in the file `p`.
    pub fn write_at(p: &Path, at: u64, b: &[u8]) {
        use reims_apfs::file_at::FileAt as _;
        OpenOptions::new()
            .write(true)
            .open(p)
            .unwrap()
            .write_all_at(b, at)
            .unwrap();
    }

    /// A volume of a container the tests form: its name, role, volume group (zero for none) and
    /// whether it is the group's System volume, and its tree: each path with `None` for a
    /// directory, or a file's bytes.
    pub struct Vol {
        pub name: &'static str,
        pub role: u16,
        pub group: [u8; 16],
        pub system: bool,
        pub items: Vec<(String, Option<Vec<u8>>)>,
    }

    /// [`write_container_at`] over `part` of `disk`.
    fn write_container(disk: &Path, part: &crate::gpt::Partition, vols: Vec<Vol>) {
        write_container_at(disk, part.offset(), part.len(), vols);
    }

    /// Forms a container of `vols` in the `len` bytes of `disk` from `base`, and writes each file's
    /// bytes where the container places them.
    pub fn write_container_at(disk: &Path, base: u64, len: u64, vols: Vec<Vol>) {
        write_container_with_link(disk, base, len, vols, None);
    }

    /// [`write_container_at`], with the symbolic link `link` in Preboot, its path and its target.
    fn write_container_with_link(
        disk: &Path,
        base: u64,
        len: u64,
        vols: Vec<Vol>,
        link: Option<(String, &str)>,
    ) {
        use reims_apfs::write::{self as w, fsbuild};
        let mut files = Vec::new();
        let defs: Vec<_> = vols
            .iter()
            .enumerate()
            .map(|(i, v)| {
                let mut items: Vec<fsbuild::Item> = v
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
                    })
                    .collect();
                if let Some((path, target)) = link.as_ref().filter(|_| v.name == "Preboot") {
                    items.push(fsbuild::Item {
                        path: path.clone(),
                        kind: fsbuild::Kind::Symlink(target.as_bytes().to_vec()),
                        mode: 0o777,
                        uid: 0,
                        gid: 0,
                    });
                }
                let built = fsbuild::build(&items, w::FORMAT_TIME).unwrap();
                files.push(
                    built
                        .stream_items
                        .iter()
                        .map(|k| v.items[*k].1.clone().unwrap())
                        .collect::<Vec<_>>(),
                );
                let mut def = w::VolumeDef::of(v.name, [i as u8 + 1; 16], v.role, built);
                def.system = v.system;
                def.group = v.group;
                def
            })
            .collect();
        let block = w::geometry::BLOCK_SIZE;
        let formed = w::container(
            len / block,
            [9; 16],
            w::FORMAT_TIME,
            w::key_os_version("26B131").unwrap(),
            defs,
            None,
        )
        .unwrap();
        for (addr, b) in &formed.blocks {
            write_at(disk, base + addr * block, b);
        }
        for (firsts, bytes) in formed.stream_blocks.iter().zip(&files) {
            for (runs, b) in firsts.iter().zip(bytes) {
                let blks: Vec<u64> = runs.iter().flat_map(|r| r.clone()).collect();
                for (k, chunk) in b.chunks(block as usize).enumerate() {
                    write_at(disk, base + blks[k] * block, chunk);
                }
            }
        }
    }

    /// The restore's macOS LocalPolicy's path in iSCPreboot, for NVRAM `n`.
    pub fn policy_path(n: &Nvram) -> String {
        format!(
            "{}/LocalPolicy/{}",
            n.group.to_string().to_uppercase(),
            policy::file_name(n.local_policy_nonce(), policy::Kind::MacOs)
        )
    }

    /// An iBoot system container of the tests' own at `t`'s first partition of `disk`: its
    /// iSCPreboot holds the volume group's macOS LocalPolicy for NVRAM `n`, as the restore writes
    /// it, where `policy`; where not, no directory of the group, as a 27.2.1 first boot's EACS
    /// leaves it **\[measured\]**.
    pub fn write_isc(disk: &Path, t: &Table, n: &Nvram, policy: bool) {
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
                group: [0; 16],
                system: false,
                items,
            }],
        );
    }

    /// A main container of the tests' own at `t`'s main partition of `disk`: a System volume in
    /// volume group `group`, a Preboot volume holding the group's `var/db`, with EACS's request in
    /// it where `request`, and the group's Data volume where `data`.
    pub fn write_main(disk: &Path, t: &Table, group: Uuid, request: bool, data: bool) {
        write_main_with(disk, t, group, request, data, false);
    }

    /// [`write_main`], the request, where `linked`, at Preboot's root and the group's `var/db`
    /// holding a link to it, there with the request or without, as a restore of macOS 27 lays it.
    pub fn write_main_with(
        disk: &Path,
        t: &Table,
        group: Uuid,
        request: bool,
        data: bool,
        linked: bool,
    ) {
        use reims_apfs::ondisk::apfs::{ROLE_DATA, ROLE_PREBOOT, ROLE_SYSTEM};
        let g = group.to_string().to_uppercase();
        let mut preboot = vec![
            (g.clone(), None),
            (format!("{g}/var"), None),
            (format!("{g}/var/db"), None),
        ];
        let at = format!("{g}/{}", plan::EACS_COOKIE);
        if request {
            let cookie = plan::eacs_cookie(group, t.main().guid).to_vec();
            let path = if linked {
                plan::EACS_COOKIE_AT_ROOT.to_owned()
            } else {
                at.clone()
            };
            preboot.push((path, Some(cookie)));
        }
        let mut vols = vec![
            Vol {
                name: "Macintosh HD",
                role: ROLE_SYSTEM,
                group: *group.as_bytes(),
                system: true,
                items: Vec::new(),
            },
            Vol {
                name: "Preboot",
                role: ROLE_PREBOOT,
                group: [0; 16],
                system: false,
                items: preboot,
            },
        ];
        if data {
            vols.push(Vol {
                name: "Macintosh HD - Data",
                role: ROLE_DATA,
                group: *group.as_bytes(),
                system: false,
                items: Vec::new(),
            });
        }
        let link = linked.then_some((at, "../../../.com.apple.eacs"));
        let part = t.main();
        write_container_with_link(disk, part.offset(), part.len(), vols, link);
    }

    /// The CRC-32 of `len` bytes of `p` at `at`.
    pub fn crc_at(p: &Path, at: u64, len: u64) -> u32 {
        use reims_apfs::file_at::FileAt as _;
        let f = File::open(p).unwrap();
        let mut h = crc32fast::Hasher::new();
        let mut buf = vec![0u8; 1 << 20];
        let mut done = 0;
        while done < len {
            let n = buf
                .len()
                .min(usize::try_from(len - done).unwrap_or(usize::MAX));
            f.read_exact_at(&mut buf[..n], at + done).unwrap();
            h.update(&buf[..n]);
            done += n as u64;
        }
        h.finalize()
    }

    /// The CRC-32 of the disk's iBoot system container's partition in `d`.
    pub fn isc_crc(d: &Path, t: &Table) -> u32 {
        crc_at(&d.join(DISK), t.isc().offset(), t.isc().len())
    }

    /// A finished restore for EACS in `d`, of the tests' own containers: the disk's table, an
    /// iBoot system container holding the macOS LocalPolicy, a main container holding EACS's
    /// request, the auxiliary storage, and the copies the restore keeps for finishing; with
    /// `vm.toml`'s neighbours a restore writes. Returns the table, NVRAM and the trimmed
    /// auxiliary storage.
    pub fn restore_for_eacs(d: &Path) -> (Table, Nvram, Vec<u8>) {
        let table = Table::layout(LEN).unwrap();
        let f = Files::new(d);
        f.make(LEN).unwrap();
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
        (table, n, a)
    }

    /// The disk an upgrade of `old` starts from, in `d`, made both ways: of a clone, and copied.
    #[cfg(test)]
    pub(crate) fn upgrades_disks(d: &Path, old: &upgrade::Old) -> [PathBuf; 2] {
        let f = Files::new(d);
        f.make_from(old, 0).unwrap();
        let copied = d.join("copied");
        let len = old.table.sectors * crate::gpt::SECTOR;
        copy_ranges(&File::open(&old.disk).unwrap(), len, &old.kept(), &copied).unwrap();
        [f.part(DISK), copied]
    }

    /// The guest's auxiliary storage after a boot: NVRAM's policy nonces not the restore's, and
    /// `entries` entries counted in the ean storage (1, the restore's `aptk`, before the
    /// keystore makes its keys).
    pub fn guest_aux(d: &Path, n: &Nvram, entries: u32) {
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
    pub fn boot_by_eacs(d: &Path, t: &Table, n: &Nvram) {
        let disk = d.join(DISK);
        write_isc(&disk, t, n, false);
        write_main(&disk, t, n.group, false, true);
        guest_aux(d, n, 3);
    }

    /// The restore's copy of the iBoot system container in `d` (`isc.pre-eacs`), as a container of
    /// the tests' own whose iSCPreboot holds the IPSW's `SFR/current/SystemVersion.plist` of macOS
    /// `version` (`build`), as the restore writes it.
    pub fn write_isc_copy(d: &Path, version: &str, build: &str) {
        use reims_apfs::ondisk::apfs::ROLE_PREBOOT;
        let mut v = Dictionary::new();
        v.insert("ProductBuildVersion".into(), Value::String(build.into()));
        v.insert("ProductName".into(), Value::String("macOS".into()));
        v.insert("ProductVersion".into(), Value::String(version.into()));
        let mut plist = Vec::new();
        Value::Dictionary(v).to_writer_xml(&mut plist).unwrap();
        let copy = d.join(EACS_ISC);
        let _ = std::fs::remove_file(&copy);
        let len: u64 = 128 << 20;
        crate::sys::set_len(&File::create(&copy).unwrap(), len).unwrap();
        let part = crate::gpt::Partition {
            kind: Uuid::nil(),
            guid: Uuid::nil(),
            name: "iSC",
            first: 0,
            last: len / crate::gpt::SECTOR - 1,
        };
        write_container(
            &copy,
            &part,
            vec![Vol {
                name: "iSCPreboot",
                role: ROLE_PREBOOT,
                group: [0; 16],
                system: false,
                items: vec![
                    ("SFR".into(), None),
                    ("SFR/current".into(), None),
                    ("SFR/current/SystemVersion.plist".into(), Some(plist)),
                ],
            }],
        );
    }
}

#[cfg(test)]
mod tests {
    use super::testkit::*;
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
    fn what_lies_between_ranges_is_the_rest() {
        assert_eq!(between(&[], 9), [(0, 9)]);
        assert_eq!(between(&[(0, 2), (4, 5), (5, 9)], 9), [(2, 4)]);
        assert_eq!(between(&[(1, 2), (4, 8)], 9), [(0, 1), (2, 4), (8, 9)]);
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

    /// Each file of a restore is on the disk whole before it takes its name, and then the
    /// directory with every name in it: after a power cut a VM that reads as finished has them all.
    #[test]
    fn a_restores_files_are_synced_before_they_take_their_names() {
        use crate::sys::syncs::{Holds, Synced, watch};
        let d = std::fs::canonicalize(temp_dir()).unwrap();
        let f = Files::new(&d);
        f.make(1 << 20).unwrap();
        std::fs::write(f.part(AUX_TRIMMED), b"nvram").unwrap();
        std::fs::write(f.part(EACS_DISK), b"disk").unwrap();
        let disk = File::open(f.part(DISK)).unwrap();
        let ((), mut synced) = watch(|| {
            // As Files::keep_for_eacs keeps them.
            copy_sparse(&disk, 0, 8192, &f.part(EACS_ISC)).unwrap();
            copy_sparse(&disk, 0, 4096, &f.part(EACS_AUX)).unwrap();
            f.finish(7, b"070701 a bundle").unwrap();
        });
        drop(disk);
        let mut names = [
            DISK,
            AUX,
            AUX_TRIMMED,
            CONFIG,
            EACS_ISC,
            EACS_AUX,
            EACS_DISK,
            MACHINE_IDENTIFIER,
        ];
        names.sort_unstable();
        // A directory is synced on Unix alone.
        if cfg!(unix) {
            let last = synced.pop().unwrap();
            assert_eq!(last.path, d);
            assert_eq!(last.holds, Holds::Names(names.map(String::from).to_vec()));
        }
        for n in names {
            let want = Synced {
                path: f.part(n),
                holds: Holds::Bytes(std::fs::read(d.join(n)).unwrap()),
            };
            assert!(synced.contains(&want), "{n}");
        }
        std::fs::remove_dir_all(&d).unwrap();
    }

    /// The auxiliary storage a failed first boot's is put back with is on the disk before it takes
    /// its names.
    #[test]
    fn the_auxiliary_storage_put_back_is_synced_before_its_names() {
        use crate::sys::syncs::{Holds, Synced, watch};
        let d = std::fs::canonicalize(temp_dir()).unwrap();
        let (put, mut synced) = watch(|| put_aux(&d, b"nvram"));
        put.unwrap();
        synced.retain(|s| s.path != d);
        let want = [AUX_TRIMMED, AUX].map(|n| Synced {
            path: d.join(format!("{n}.new")),
            holds: Holds::Bytes(std::fs::read(d.join(n)).unwrap()),
        });
        assert_eq!(synced, want);
        std::fs::remove_dir_all(&d).unwrap();
    }

    fn read_at(p: &Path, at: u64, n: usize) -> Vec<u8> {
        use reims_apfs::file_at::FileAt as _;
        let mut b = vec![0u8; n];
        File::open(p).unwrap().read_exact_at(&mut b, at).unwrap();
        b
    }

    /// [`restore_for_eacs`] in a new directory of its own, returned first.
    fn restored_for_eacs() -> (PathBuf, Table, Nvram, Vec<u8>) {
        let d = temp_dir();
        let (t, n, a) = restore_for_eacs(&d);
        (d, t, n, a)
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
        assert_eq!(finish_eacs(&d, false).unwrap(), Finish::Ready);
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
        assert!(finish_eacs(&d, false).is_err(), "nothing left to finish");
        std::fs::remove_dir_all(&d).unwrap();
    }

    /// Before any boot, or after one stopped before EACS deleted anything, finishing changes
    /// nothing and says the first boot is still to run.
    #[test]
    fn finishing_eacs_before_the_first_boot_changes_nothing() {
        let (d, t, n, a) = restored_for_eacs();
        let restored_isc = isc_crc(&d, &t);
        assert!(isc_holds(&d.join(DISK), &policy_path(&n)).unwrap());
        assert_eq!(finish_eacs(&d, false).unwrap(), Finish::FirstBootLeft);
        assert_eq!(std::fs::read(d.join(AUX_TRIMMED)).unwrap(), a);
        assert_eq!(isc_crc(&d, &t), restored_isc);
        assert!(d.join(EACS_ISC).exists() && d.join(EACS_AUX).exists());
        assert!(!d.join(EACS_TRIES).exists(), "no try counted");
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
        let e = finish_eacs(&d, false).unwrap_err();
        assert!(e.downcast_ref::<GiveUp>().is_some(), "{e:#}");
        let e = e.to_string();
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
        let main = Main::read(&d.join(DISK)).unwrap();
        assert_eq!(
            (main.request, main.data, main.group),
            (Some(path), false, n.group)
        );
        boot_by_eacs(&d, &t, &n);
        let main = Main::read(&d.join(DISK)).unwrap();
        assert_eq!((main.request, main.data), (None, true));
        std::fs::remove_dir_all(&d).unwrap();
    }

    /// A first boot that made the Data volume but left EACS's request on Preboot, as a 27.2.1
    /// first boot under TCG did when it failed to delete `PreLoginData` **\[measured\]**: finishing
    /// puts the restore's iSC and nonces back for one more first boot, keeps the copies, and
    /// finishes after a boot that removes the request.
    #[test]
    fn finishing_eacs_after_a_boot_that_left_its_request_readies_another() {
        let (d, t, n, _) = restored_for_eacs();
        let restored_isc = isc_crc(&d, &t);
        std::fs::write(d.join(EACS_DISK), b"the restored disk").unwrap();
        for k in 1..EACS_MAX_AGAIN {
            boot_by_eacs(&d, &t, &n);
            write_main(&d.join(DISK), &t, n.group, true, true);
            let Finish::BootAgain(e) = finish_eacs(&d, false).unwrap() else {
                panic!("not readied for another first boot");
            };
            assert!(e.contains("left the request for it on Preboot"), "{e}");
            let next = k + 1;
            assert!(
                e.contains(&format!("try {next} of {EACS_MAX_AGAIN}")),
                "{e}"
            );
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
        assert_eq!(finish_eacs(&d, false).unwrap(), Finish::Ready);
        for f in [EACS_ISC, EACS_AUX, EACS_DISK, EACS_AGAIN] {
            assert!(!d.join(f).exists(), "{f} is left");
        }
        std::fs::remove_dir_all(&d).unwrap();
    }

    /// The request at Preboot's root, found through the link in the group's `var/db`: the first
    /// boot is still to run while it is there, and a boot that couldn't clear the group's
    /// directory, and so left the link, has removed it, so the VM is ready after that one boot.
    #[test]
    fn finishing_eacs_after_a_boot_that_left_only_the_link_is_done() {
        let (d, t, n, _) = restored_for_eacs();
        write_main_with(&d.join(DISK), &t, n.group, true, false, true);
        let main = Main::read(&d.join(DISK)).unwrap();
        assert!(main.request.is_some() && !main.data);
        assert_eq!(finish_eacs(&d, false).unwrap(), Finish::FirstBootLeft);
        boot_by_eacs(&d, &t, &n);
        write_main_with(&d.join(DISK), &t, n.group, false, true, true);
        let main = Main::read(&d.join(DISK)).unwrap();
        assert!(main.request.is_none() && main.data);
        assert_eq!(finish_eacs(&d, false).unwrap(), Finish::Ready);
        assert!(!d.join(EACS_AGAIN).exists());
        std::fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn finishing_eacs_gives_up_when_every_boot_leaves_its_request() {
        let (d, t, n, _) = restored_for_eacs();
        boot_by_eacs(&d, &t, &n);
        write_main(&d.join(DISK), &t, n.group, true, true);
        let guests_isc = isc_crc(&d, &t);
        let k = EACS_MAX_AGAIN - 1;
        std::fs::write(d.join(EACS_AGAIN), format!("{k}\n")).unwrap();
        let a = std::fs::read(d.join(AUX_TRIMMED)).unwrap();
        let e = finish_eacs(&d, false).unwrap_err();
        assert!(e.downcast_ref::<GiveUp>().is_some(), "{e:#}");
        let e = e.to_string();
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
            let Finish::BootAgain(e) = finish_eacs(&d, false).unwrap() else {
                panic!("not readied for another first boot");
            };
            assert!(
                e.contains("was cut short before its Data volume was ready"),
                "{e}"
            );
            assert!(e.contains("losing only what that boot wrote"), "{e}");
            assert!(e.contains(&format!("try 2 of {EACS_MAX_TRIES}")), "{e}");
            assert_eq!(
                std::fs::read(d.join(DISK)).unwrap(),
                b"the restored disk",
                "policy left: {policy_left}"
            );
            assert_eq!(std::fs::read(d.join(AUX_TRIMMED)).unwrap(), a);
            assert_eq!(std::fs::read_to_string(d.join(EACS_TRIES)).unwrap(), "1\n");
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
        let Finish::BootAgain(e) = finish_eacs(&d, false).unwrap() else {
            panic!("not readied for another first boot");
        };
        assert!(e.contains("was cut short"), "{e}");
        assert_eq!(std::fs::read(d.join(DISK)).unwrap(), b"the restored disk");
        assert_eq!(std::fs::read_to_string(d.join(EACS_TRIES)).unwrap(), "1\n");
        std::fs::remove_dir_all(&d).unwrap();
    }

    /// A first boot that ended after the keystore made its keys, with EACS's request left and no
    /// Data volume yet, as one whose eraser crashed can: finishing puts the restore's iSC and
    /// nonces back, needs no copy of the disk, says that no Data volume was made, and counts the
    /// boot among the [`EACS_MAX_TRIES`] tries, not the [`EACS_MAX_AGAIN`] of a boot that made it.
    #[test]
    fn a_first_boot_that_ended_before_its_data_volume_is_a_try() {
        let (d, t, n, _) = restored_for_eacs();
        let restored_isc = isc_crc(&d, &t);
        let ended = || {
            boot_by_eacs(&d, &t, &n);
            write_main(&d.join(DISK), &t, n.group, true, false);
            finish_eacs(&d, false)
        };
        for k in 1..=EACS_MAX_AGAIN {
            assert_eq!(
                ended().unwrap(),
                Finish::BootAgain(format!(
                    "macOS's first boot ended before it made its Data volume: starting it again \
                     (try {} of {EACS_MAX_TRIES})",
                    k + 1
                ))
            );
            assert_eq!(isc_crc(&d, &t), restored_isc);
            assert_eq!(count_at(&d.join(EACS_TRIES)), k);
            assert!(!d.join(EACS_AGAIN).exists());
            assert!(d.join(EACS_ISC).is_file() && d.join(EACS_AUX).is_file());
        }
        // Where nothing helps, it ends after the last try, with what the boots did.
        std::fs::write(d.join(EACS_TRIES), format!("{}\n", EACS_MAX_TRIES - 1)).unwrap();
        let e = ended().unwrap_err();
        assert!(e.downcast_ref::<GiveUp>().is_some(), "{e:#}");
        assert_eq!(
            e.to_string(),
            "macOS's first boot did not make its Data volume in 20 tries (the last ended before \
             it did): restore the VM again"
        );
        std::fs::remove_dir_all(&d).unwrap();
    }

    /// Each first boot whose eraser crashed is one of the [`EACS_MAX_TRIES`] tries, those EACS
    /// failed among them, and needs nothing put back; the last gives up.
    #[test]
    fn an_erasers_crash_counts_as_a_try() {
        let dir = temp_dir();
        let d = dir.as_path();
        assert_eq!(
            eraser_crashed(d).unwrap(),
            "macOS did not finish setting up its disk, as happens by chance: starting it again \
             (try 2 of 20)"
        );
        std::fs::write(d.join(EACS_TRIES), "17\n").unwrap();
        assert!(eraser_crashed(d).unwrap().ends_with("(try 19 of 20)"));
        assert!(eraser_crashed(d).unwrap().ends_with("(try 20 of 20)"));
        let e = eraser_crashed(d).unwrap_err();
        assert!(e.downcast_ref::<GiveUp>().is_some(), "{e}");
        assert_eq!(std::fs::read_to_string(d.join(EACS_TRIES)).unwrap(), "19\n");
        assert_eq!(std::fs::read_dir(d).unwrap().count(), 1);
        std::fs::remove_dir_all(d).unwrap();
    }

    /// After [`EACS_MAX_TRIES`] first boots cut short, finishing leaves the VM as it is and
    /// gives up, naming what to do next.
    #[test]
    fn finishing_eacs_gives_up_after_its_first_boots_are_cut_short() {
        let (d, t, n, _) = restored_for_eacs();
        std::fs::write(d.join(EACS_DISK), b"the restored disk").unwrap();
        std::fs::write(d.join(EACS_TRIES), format!("{}\n", EACS_MAX_TRIES - 1)).unwrap();
        write_isc(&d.join(DISK), &t, &n, false);
        guest_aux(&d, &n, 1);
        let guests_isc = isc_crc(&d, &t);
        let e = finish_eacs(&d, false).unwrap_err();
        assert!(e.downcast_ref::<GiveUp>().is_some(), "{e:#}");
        let e = e.to_string();
        assert!(e.contains("was cut short"), "{e}");
        assert!(e.contains("restore the VM again"), "{e}");
        assert_eq!(isc_crc(&d, &t), guests_isc, "left as it is");
        std::fs::remove_dir_all(&d).unwrap();
    }

    /// Where the file system makes clones (APFS, btrfs, XFS, ReFS), the restore keeps a clone of
    /// its disk to start again from, the same bytes, which the guest's writes to the disk leave
    /// as they were; where it makes none, it keeps nothing. The file system the test runs on
    /// takes one arm or the other, as a clone of a file there answers.
    #[test]
    fn a_restore_keeps_a_clone_of_its_disk_where_the_file_system_makes_one() {
        let d = temp_dir();
        std::fs::write(d.join("a"), b"a file").unwrap();
        let clones = clone_file(&d.join("a"), &d.join("b"));
        for n in ["a", "b"] {
            let _ = std::fs::remove_file(d.join(n));
        }
        let f = Files::new(&d);
        f.make(1 << 20).unwrap();
        write_at(&f.part(DISK), 0x1000, b"the restored disk");
        assert_eq!(f.keep_disk_for_eacs(), clones);
        let kept = f.part(EACS_DISK);
        if clones {
            assert_eq!(std::fs::metadata(&kept).unwrap().len(), 1 << 20);
            assert_eq!(read_at(&kept, 0x1000, 17), b"the restored disk");
            write_at(&f.part(DISK), 0x1000, b"the guest's bytes");
            assert_eq!(read_at(&kept, 0x1000, 17), b"the restored disk", "a clone");
        } else {
            assert!(!kept.exists(), "no copy where no clone is made");
        }
        f.discard();
        assert_eq!(std::fs::read_dir(&d).unwrap().count(), 0);
        std::fs::remove_dir(&d).unwrap();
    }

    /// Where the file system makes no clone (ext4, for one), the restore keeps no copy of its
    /// disk: a copy wrote the disk's every byte again (25 GiB of 27.3's) for a rollback that
    /// readied no recorded first boot, and a first boot that fails then leaves the VM to be
    /// restored again ([`start_again`]).
    #[test]
    fn a_restore_keeps_no_copy_of_its_disk_where_no_clone_is_made() {
        let d = temp_dir();
        let f = Files::new(&d);
        f.make(1 << 20).unwrap();
        write_at(&f.part(DISK), 0x1000, b"the restored disk");
        assert!(!f.keep_disk_for_eacs_with(&|_, _| false));
        assert!(!f.part(EACS_DISK).exists());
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
            let Finish::BootAgain(e) = finish_eacs(&d, false).unwrap() else {
                panic!("not readied for another first boot");
            };
            assert_eq!(
                e,
                format!(
                    "macOS did not finish setting up its disk, as happens by chance: starting it \
                     again from the restored disk (try {} of {EACS_MAX_TRIES})",
                    t + 1
                )
            );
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
        let e = finish_eacs(&d, false).unwrap_err();
        assert!(e.downcast_ref::<GiveUp>().is_some(), "{e:#}");
        let e = e.to_string();
        assert!(e.contains(&format!("in {EACS_MAX_TRIES} tries")), "{e}");
        assert!(e.contains("restore the VM again"), "{e}");
        assert_eq!(
            std::fs::read(d.join(DISK)).unwrap(),
            b"the guest's disk",
            "left as it is"
        );
        std::fs::remove_dir_all(&d).unwrap();
    }

    /// A release whose first boot fails every time, as 27.0.1 (26A434)'s template migration did
    /// in 5 of 5 first boots, gives up after its last failed boot saying so, and asks for the
    /// current release rather than for a restore of the same one, which would fail the same way;
    /// another release's give-up asks for a restore again, as before. The release is the one the
    /// restore's copy of the iBoot system container records.
    #[test]
    fn finishing_eacs_gives_up_on_a_release_that_always_fails_naming_another() {
        let (d, _) = failed_first_boot();
        std::fs::write(d.join(EACS_TRIES), format!("{}\n", EACS_MAX_TRIES - 1)).unwrap();
        write_isc_copy(&d, "27.0.1", "26A434");
        let e = finish_eacs(&d, false).unwrap_err();
        assert!(e.downcast_ref::<GiveUp>().is_some(), "{e:#}");
        let e = e.to_string();
        assert!(
            e.starts_with(
                "macOS 27.0.1 (26A434)'s first boot did not make its Data volume in 20 tries"
            ),
            "{e}"
        );
        assert!(
            e.ends_with("restore the VM from the current release instead"),
            "{e}"
        );
        write_isc_copy(&d, "27.2.1", "26B131");
        let e = finish_eacs(&d, false).unwrap_err().to_string();
        assert!(e.ends_with("restore the VM again"), "{e}");
        std::fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn finishing_eacs_after_a_failed_first_boot_needs_the_restored_disk() {
        let (d, _) = failed_first_boot();
        std::fs::remove_file(d.join(EACS_DISK)).unwrap();
        let e = finish_eacs(&d, false).unwrap_err();
        assert!(e.downcast_ref::<GiveUp>().is_some(), "{e:#}");
        let e = e.to_string();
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

    /// The largest disk is the last whole GiB whose main container the writer forms, the other
    /// two far below it, and a larger one is refused with that size.
    #[test]
    fn a_disk_larger_than_the_writer_forms_is_refused() {
        use reims_apfs::write::geometry::{BLOCK_SIZE, Geometry};
        let formed = |disk: u64| {
            let t = Table::layout(disk).unwrap();
            t.parts
                .each_ref()
                .map(|p| Geometry::of(p.len() / BLOCK_SIZE).second_address_offset < BLOCK_SIZE)
        };
        assert_eq!(formed(MAX_DISK), [true, true, true]);
        assert_eq!(formed(MAX_DISK + (1 << 30)), [true, false, true]);
        check_disk(MAX_DISK).unwrap();
        assert_eq!(
            check_disk(3 << 40).unwrap_err().to_string(),
            "a 3072 GB disk is too large: the largest disk an arm64 VM can be made with is 2840 GB"
        );
    }

    #[test]
    fn a_restore_needs_the_space_it_writes() {
        let d = temp_dir();
        let need = space_needed(10 << 30, 8 << 30);
        assert_eq!(need, (20 << 30) + (64 << 20));
        assert!(check_space(&d, need, need).is_ok());
        let e = check_space(&d, need - 1, need).unwrap_err().to_string();
        assert!(e.contains("21.5 GB"), "{e}");
        assert!(free_space(&d.join("not/made/yet")).unwrap() > 0);
        assert!(check_upgrade_space(&d, need, need).is_ok());
        let e = check_upgrade_space(&d, need - 1, need).unwrap_err();
        assert!(e.to_string().ends_with(": free some space"), "{e}");
        std::fs::remove_dir_all(&d).unwrap();
    }

    /// Where the VM's file system makes no clone (ext4, for one), the restore keeps no copy of
    /// its disk, so its check before it writes anything counts none: the space it needs is the
    /// disk's and the auxiliary storage's alone, wherever the VM goes, and its refusal, checked
    /// word for word with the directory it names, speaks of no copy.
    #[test]
    fn a_restore_where_no_clone_is_made_needs_no_room_for_a_copy() {
        let d = temp_dir();
        let need = space_needed(10 << 30, 8 << 30);
        assert_eq!(need, (10 << 30) + (8 << 30) + SLACK + 2 * AUX_SIZE);
        let e = check_space(&d, need - 1, need).unwrap_err().to_string();
        assert_eq!(
            e,
            format!(
                "the restore needs about 21.5 GB free in {}, and there are 21.5 GB: free some \
                 space, or restore onto another disk",
                d.display()
            )
        );
        std::fs::remove_dir(&d).unwrap();
    }

    #[test]
    fn secrets_bind_nvram_to_the_disk() {
        let t = Table::layout(64 << 30).unwrap();
        let s = Secrets::generate(Some(0xabc), &t).unwrap();
        assert_eq!(s.ecid, 0xabc);
        assert_eq!(s.nvram.container, t.main().guid);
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
