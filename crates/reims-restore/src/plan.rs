//! What a restore writes onto the disk, as data: each container's volumes, and each volume's
//! entries with where every file's bytes come from (docs/design.md, "The disk"). The pipeline
//! builds the plan from the IPSW's manifest and the VM's tickets and policies; reims-apfs writes
//! it. Paths, modes and owners are those of a fresh restore by Virtualization.framework of
//! 27.2.1 **\[vz\]**.

use std::collections::BTreeSet;
use std::sync::Arc;

use anyhow::{Result, ensure};
use plist::{Dictionary, Value};
use reims_apfs::ondisk::apfs;
use uuid::Uuid;

use crate::img4::hash_name;
use crate::manifest::{BuildManifest, Identity};
use crate::xml_plist;

/// The recoveryOS container's volume group, the same on every Apple silicon Mac and VM **\[vz\]**.
pub const RECOVERY_GROUP: Uuid = Uuid::from_u128(0x3d3287de_280d_4619_aaab_d97469ca9c71);

/// A volume's role, as APFS records it: the superblock's `apfs_role`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u16)]
pub enum Role {
    System = apfs::ROLE_SYSTEM,
    Preboot = apfs::ROLE_PREBOOT,
    Recovery = apfs::ROLE_RECOVERY,
    Update = apfs::ROLE_UPDATE,
    Xart = apfs::ROLE_XART,
    Hardware = apfs::ROLE_HARDWARE,
}

/// Where a file's bytes come from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Data {
    /// Bytes the restore makes: a ticket, a policy, a plist.
    Bytes(Arc<[u8]>),
    /// An IPSW member as stored, streamed.
    Member(String),
    /// An IPSW member's plaintext, streamed (`image::plain_stream`): an Apple Encrypted Archive
    /// decrypted, a deflated member inflated, any other member as stored.
    Plain(String),
    /// A member's IM4P stitched to a manifest, as `component` (`img4::personalize`).
    Stitched {
        component: String,
        member: String,
        manifest: Arc<[u8]>,
    },
    /// The system volume's root hash IM4P (`img4::RootHash::system_im4p`) stitched to a
    /// manifest: its hashes are those of the seal reims-apfs gives the system volume, so the
    /// writer makes this once the system volume is sealed, and the system volume comes first. The
    /// manifest's `isys` digest names the IPSW's root hash IM4P, not this one; nothing checks it
    /// under Ambrosia (docs/design.md, "The system volume's seal").
    SealedRootHash { manifest: Arc<[u8]> },
}

/// What an entry is.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Node {
    Dir,
    File(Data),
    /// A symbolic link to the target given.
    Symlink(String),
    /// A clone of the file at the path given, in the same volume, made before it.
    Clone(String),
}

/// One file, directory or link.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Entry {
    /// Its path from the volume's root, without a leading `/`.
    pub path: String,
    pub node: Node,
    pub mode: u16,
    pub uid: u32,
    pub gid: u32,
}

/// What a volume holds.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Content {
    /// These entries, each after its parent.
    Entries(Vec<Entry>),
    /// The system volume: the volume of the IPSW's OS image, member `image`, with the canonical
    /// metadata of member `mtree` (`Ap,SystemVolumeCanonicalMetadata`, IM4P `msys`), sealed by
    /// reims-apfs to a root hash of its own. Member `root_hash` (`SystemVolume`, IM4P `isys`) is
    /// the IPSW's signed root hash, of Apple's seal, which ours need not equal; the boot
    /// directories' `root_hash.img4` carry ours ([`Data::SealedRootHash`]).
    SealedSystem {
        image: String,
        mtree: String,
        root_hash: String,
    },
}

/// One volume.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Volume {
    pub name: &'static str,
    pub role: Role,
    pub uuid: Uuid,
    /// The volume group it belongs to, if any.
    pub group: Option<Uuid>,
    pub content: Content,
}

/// The three containers' volumes, in the order they are made: the iBoot system container's, the
/// main container's, the recoveryOS container's.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Plan {
    pub isc: Vec<Volume>,
    pub main: Vec<Volume>,
    pub recovery: Vec<Volume>,
}

/// What the plan is made from.
pub struct Inputs<'a> {
    /// The IPSW's build manifest, and whether it has a member.
    pub manifest: &'a BuildManifest,
    pub has: &'a dyn Fn(&str) -> bool,
    /// Every member's name, for the BootabilityBundle's.
    pub names: &'a [String],
    pub install: Identity<'a>,
    pub erase: Identity<'a>,
    pub ecid: u64,
    /// The volume group: the Data volume's UUID.
    pub group: Uuid,
    pub boot_manifest: Arc<[u8]>,
    pub sfr_manifest: Arc<[u8]>,
    pub cryptex1_ticket: Arc<[u8]>,
    /// The macOS LocalPolicy and its recoveryOS's, and their file names.
    pub policy: (String, Arc<[u8]>),
    pub policy_recovery: (String, Arc<[u8]>),
    /// The recoveryOS container's LocalPolicy, from TSS, and its `ronh` in upper-case hex.
    pub recovery_os_policy: Arc<[u8]>,
    pub ronh: String,
    /// The main container's partition GUID, which EACS's cookie names, where the guest's first
    /// boot is to make the Data volume itself ([`eacs_cookie`]); `None` where the VM keeps one,
    /// which that boot brings to the new macOS ([`migration_cookie`]).
    pub eacs_store: Option<Uuid>,
    /// What an upgraded VM keeps of its old Preboot ([`crate::upgrade`]), each after its parent:
    /// one of a path the restore writes itself stays out.
    pub records: Vec<Entry>,
}

/// Where a restore that leaves the Data volume out puts EACS's cookie, under the volume group's
/// directory in the main container's Preboot **\[measured\]**.
pub const EACS_COOKIE: &str = "var/db/.com.apple.eacs";

/// Where the cookie's bytes are for macOS 27 and later, at the root of Preboot: [`EACS_COOKIE`] is
/// a link to them there, for the reason `Inputs::cookie_is_linked` gives.
pub const EACS_COOKIE_AT_ROOT: &str = ".com.apple.eacs";

/// The cookie that has the guest's first boot erase and make the Data volume (EACS, erase all
/// content and settings) of `group`, on the main container's partition `store`. At a boot that
/// finds it, BaseSystem's `migrationModeSwitcher` reads `MigrationMode` (2 starts EACS) and
/// `obliterationKickStarter` hands `MobileObliterationOptions` to `mobile_obliterator`, which,
/// for `ObliterateDataPartition`, makes the Data volume of `PreservedVolumeGroupUUID`, encrypted,
/// and the keystore's keys for it, then resets the VM **\[measured\]** (docs/design.md, "The Data
/// volume, by EACS").
pub fn eacs_cookie(group: Uuid, store: Uuid) -> Arc<[u8]> {
    let mut o = Dictionary::new();
    o.insert(
        "ObliterationType".into(),
        Value::String("ObliterateDataPartition".into()),
    );
    o.insert(
        "PreservedVolumeGroupUUID".into(),
        Value::String(group.to_string().to_uppercase()),
    );
    o.insert(
        "boot-physical-store-UUID".into(),
        Value::String(store.to_string().to_uppercase()),
    );
    o.insert("DisplayProgressBar".into(), Value::Boolean(true));
    let mut d = Dictionary::new();
    d.insert("MigrationMode".into(), Value::Integer(2.into()));
    d.insert("MobileObliterationOptions".into(), Value::Dictionary(o));
    xml_plist::to_xml(&Value::Dictionary(d)).into()
}

/// Where an upgrade puts the cookie of macOS's own migration, under the volume group's directory in
/// the main container's Preboot.
pub const MIGRATION_COOKIE: &str = "var/db/.com.apple.templatemigration";

/// The cookie that has the guest's first boot bring the Data volume it finds to the macOS it now
/// has, as after an update of macOS's own. `launchd` starts that boot in the mode "migration", and
/// BaseSystem's `migrationModeSwitcher` reads `MigrationMode`: 0 starts `templateMigrator`, which
/// sets the volume's content aside, copies the new macOS's `/System/Library/Templates/Data` in its
/// place, moves what is the user's back and deletes the rest and the cookie. Without it the volume
/// keeps the old macOS's part of `/Library` and `/private`, and 27.3.1 calls 26.6.2's XProtect
/// damaged at the login **\[measured\]** (docs/design.md, "Upgrading a VM").
pub fn migration_cookie() -> Arc<[u8]> {
    let mut d = Dictionary::new();
    d.insert("MigrationMode".into(), Value::Integer(0.into()));
    xml_plist::to_xml(&Value::Dictionary(d)).into()
}

/// The name of a personalized ticket in Preboot's `cryptex1/current` and `restore`: the ECID in
/// upper-case hex with no leading zeros. The guest looks for that name and doesn't boot without
/// it: for ECID 0x094757D0A5F45ECD, "object not present: name =
/// apticket.vma2macosap.94757D0A5F45ECD.im4m", then "missing personalized manifest in full
/// security" and a recovery boot **[measured, 14.6.1]**.
pub fn personalized_ticket(ecid: u64) -> String {
    format!("apticket.vma2macosap.{ecid:X}.im4m")
}

/// A volume's entries as they are added.
#[derive(Default)]
struct Tree {
    entries: Vec<Entry>,
    seen: BTreeSet<String>,
}

impl Tree {
    fn add(&mut self, path: &str, node: Node, mode: u16, owner: (u32, u32)) {
        if self.seen.insert(path.to_owned()) {
            self.entries.push(Entry {
                path: path.to_owned(),
                node,
                mode,
                uid: owner.0,
                gid: owner.1,
            });
        }
    }

    /// `path` and every directory above it, each of `mode`, those already made kept as they are.
    fn dirs(&mut self, path: &str, mode: u16) {
        let mut at = String::new();
        for part in path.split('/') {
            if !at.is_empty() {
                at.push('/');
            }
            at.push_str(part);
            self.add(&at.clone(), Node::Dir, mode, ROOT);
        }
    }

    fn file(&mut self, path: &str, data: Data, mode: u16) {
        self.add(path, Node::File(data), mode, ROOT);
    }

    /// The directory `path`, to add to by the names its entries have in it.
    fn at<'t>(&'t mut self, path: &'t str) -> Directory<'t> {
        Directory { tree: self, path }
    }
}

/// A directory of a [`Tree`].
struct Directory<'t> {
    tree: &'t mut Tree,
    path: &'t str,
}

impl Directory<'_> {
    fn dirs(self, name: &str, mode: u16) -> Self {
        self.tree.dirs(&format!("{}/{name}", self.path), mode);
        self
    }

    fn file(self, name: &str, data: Data, mode: u16) -> Self {
        let path = format!("{}/{name}", self.path);
        self.tree.file(&path, data, mode);
        self
    }
}

const ROOT: (u32, u32) = (0, 0);
/// The owner the BootabilityBundle's files carry, as Virtualization.framework's host packs them
/// **\[vz\]**.
const BOOTABILITY_OWNER: (u32, u32) = (501, 20);

/// Where a boot directory holds the kernel collection.
pub(crate) const KERNEL: &str = "System/Library/Caches/com.apple.kernelcaches/kernelcache";

/// The boot objects a boot directory holds, by the install identity's component, and where.
const BOOT_OBJECTS: &[(&str, &str)] = &[
    ("KernelCache", KERNEL),
    ("DeviceTree", "usr/standalone/firmware/devicetree.img4"),
    ("SystemVolume", "usr/standalone/firmware/root_hash.img4"),
    (
        "BaseSystemVolume",
        "usr/standalone/firmware/base_system_root_hash.img4",
    ),
    ("iBoot", "usr/standalone/firmware/iBoot.img4"),
    (
        "StaticTrustCache",
        "usr/standalone/firmware/FUD/StaticTrustCache.img4",
    ),
    (
        "Ap,BaseSystemTrustCache",
        "usr/standalone/firmware/FUD/BaseSystemTrustCache.img4",
    ),
];

/// The Cryptex1 images and their files in `cryptex1/current/`: component prefix, name.
const CRYPTEXES: &[(&str, &str)] = &[("System", "os"), ("App", "app"), ("Rosetta", "rosetta")];

impl Inputs<'_> {
    /// Whether [`EACS_COOKIE`] is a link to the cookie at Preboot's root: for macOS 27 and later.
    ///
    /// `mobile_obliterator` clears the volume group's directory in Preboot item by item and stops
    /// at the first it can't delete, then clears the root's other items all the same. The first
    /// item is `PreLoginData`, which that boot has made and `logd` writes its `uuidtext` into: at
    /// some first boots its deletion fails ("Operation not permitted"), and a cookie under the
    /// group's `var` is left, for which the VM needs its first boot again. A cookie at the root goes
    /// in either case, and a link left without it is no cookie to the guest **\[measured, 27.3.1\]**.
    /// An older macOS gets the cookie's file itself: whether it follows the link is not known.
    fn cookie_is_linked(&self) -> Result<bool> {
        let version = self.manifest.product_version()?;
        let major = version.split('.').next().and_then(|m| m.parse().ok());
        Ok(major.is_some_and(|m: u32| m >= 27))
    }

    fn path(&self, id: &Identity<'_>, component: &str) -> Result<String> {
        Ok(id.path(component)?.to_owned())
    }

    /// A boot directory's objects under `dir`, stitched to `manifest`, files of `mode` and
    /// directories of `dir_mode`.
    fn boot_dir(
        &self,
        t: &mut Tree,
        dir: &str,
        id: &Identity<'_>,
        manifest: &Arc<[u8]>,
        (dir_mode, mode): (u16, u16),
    ) -> Result<()> {
        let ticket = Data::Bytes(manifest.clone());
        t.at(dir).dirs("System/Library/Caches", dir_mode).file(
            "System/Library/Caches/apticket.der",
            ticket,
            mode,
        );
        for (component, at) in BOOT_OBJECTS {
            let member = self.path(id, component)?;
            let path = format!("{dir}/{at}");
            t.dirs(path.rsplit_once('/').map_or("", |p| p.0), dir_mode);
            let data = if *component == "SystemVolume" {
                Data::SealedRootHash {
                    manifest: manifest.clone(),
                }
            } else {
                Data::Stitched {
                    component: (*component).to_owned(),
                    member,
                    manifest: manifest.clone(),
                }
            };
            t.file(&path, data, mode);
        }
        Ok(())
    }

    /// The install identity alone, as `cryptex1/current/` and `restore/` keep the manifest.
    fn install_manifest(&self) -> Arc<[u8]> {
        let mut d = Dictionary::new();
        d.insert(
            "BuildIdentities".into(),
            Value::Array(vec![Value::Dictionary(self.install.dict().clone())]),
        );
        xml_plist::to_xml(&Value::Dictionary(d)).into()
    }

    /// The erase identity with the manifest's version keys, as the recoveryOS container keeps it.
    fn erase_manifest(&self) -> Arc<[u8]> {
        let mut d = Dictionary::new();
        d.insert(
            "BuildIdentities".into(),
            Value::Array(vec![Value::Dictionary(self.erase.dict().clone())]),
        );
        for k in ["ManifestVersion", "ProductBuildVersion", "ProductVersion"] {
            if let Some(v) = self.manifest.get(k) {
                d.insert(k.into(), v.clone());
            }
        }
        d.insert(
            "SupportedProductTypes".into(),
            Value::Array(vec![Value::String("VirtualMac2,1".into())]),
        );
        xml_plist::to_xml(&Value::Dictionary(d)).into()
    }
}

/// The members of the images a restore of `install` copies whole, as the plan places them: the
/// BaseSystem twice (the main container's Recovery and the recoveryOS container's), then each
/// Cryptex1 image the identity has.
pub fn copied_images(install: &Identity<'_>) -> Result<Vec<String>> {
    let base_system = install.path("BaseSystem")?.to_owned();
    let mut out = vec![base_system.clone(), base_system];
    for (component, _) in CRYPTEXES {
        let image = format!("Cryptex1,{component}OS");
        if install.component(&image).is_ok() {
            out.push(install.path(&image)?.to_owned());
        }
    }
    Ok(out)
}

/// Builds the plan.
pub fn plan(i: &Inputs<'_>) -> Result<Plan> {
    let g = i.group.to_string().to_uppercase();
    let r = RECOVERY_GROUP.to_string().to_uppercase();
    let boot_dir = hash_name(&i.boot_manifest);
    let sfr_dir = hash_name(&i.sfr_manifest);
    let os = i.path(&i.install, "OS")?;
    let base_system = i.path(&i.install, "BaseSystem")?;
    let system_version = "SystemVersion.plist";
    let restore_version =
        "BootabilityBundle/Restore/Bootability/System/Library/CoreServices/RestoreVersion.plist";
    let bootcaches = "usr/standalone/bootcaches.plist";
    let restore_ticket = "Firmware/Manifests/restore/macOS Customer/apticket.vma2macosap.im4m";
    let cryptex1_ticket =
        "Firmware/Manifests/restore/cryptex1/macOS Customer/apticket.vma2macosap.im4m";
    for m in [
        system_version,
        restore_version,
        bootcaches,
        restore_ticket,
        cryptex1_ticket,
    ] {
        ensure!((i.has)(m), "the IPSW has no {m}");
    }
    let member = |m: &str| Data::Member(m.to_owned());
    let bytes = |b: &Arc<[u8]>| Data::Bytes(b.clone());

    // The iBoot system container.
    let mut isc = Tree::default();
    let policies = format!("{g}/LocalPolicy");
    isc.dirs(&policies, 0o777);
    for (name, policy) in [&i.policy, &i.policy_recovery] {
        isc.at(&policies).file(name, bytes(policy), 0o666);
    }
    let policies = format!("{r}/LocalPolicy");
    isc.dirs(&policies, 0o777);
    let name = format!("{}.recovery.img4", i.ronh);
    isc.at(&policies)
        .file(&name, bytes(&i.recovery_os_policy), 0o666);
    let saved = format!("SystemRecovery/{sfr_dir}");
    isc.dirs("SFR/current", 0o755);
    isc.dirs(&saved, 0o755);
    for (dir, ticket_mode) in [("SFR/current", 0o644), (saved.as_str(), 0o666)] {
        isc.at(dir)
            .file("RestoreVersion.plist", member(restore_version), 0o666)
            .file("SystemVersion.plist", member(system_version), 0o666)
            .file("apticket.der", bytes(&i.sfr_manifest), ticket_mode)
            .file("bootcaches.plist", member(bootcaches), 0o644);
    }
    isc.add(
        &format!("SystemRecovery/{}", i.ronh),
        Node::Symlink(sfr_dir.clone()),
        0o777,
        ROOT,
    );

    let mut hardware = Tree::default();
    hardware.dirs(
        "FactoryData/System/Library/Caches/com.apple.factorydata",
        0o755,
    );
    hardware.dirs("MobileActivation/logs", 0o755);
    hardware.dirs("MobileActivation/splunk", 0o755);

    // The main container's Preboot.
    let mut pb = Tree::default();
    pb.at(&g)
        .dirs("Library/Preferences/SystemConfiguration", 0o777)
        .dirs("System/Library/CoreServices", 0o777)
        .dirs("System/Library/KernelCollections", 0o777)
        .dirs("System/Library/PrelinkedKernels", 0o777)
        .file(
            "System/Library/CoreServices/boot.efi",
            Data::Bytes(Arc::from(&[][..])),
            0o666,
        )
        .dirs("boot/System/Library/KernelCollections", 0o777);
    let boot = format!("{g}/boot/{boot_dir}");
    pb.dirs(&boot, 0o755);
    let modes = (0o755, 0o644);
    i.boot_dir(&mut pb, &boot, &i.install, &i.boot_manifest, modes)?;
    pb.file(
        &format!("{g}/boot/active"),
        Data::Bytes(boot_dir.clone().into_bytes().into()),
        0o644,
    );
    let cx = format!("{g}/cryptex1/current");
    pb.dirs(&cx, 0o777);
    let install_manifest = i.install_manifest();
    pb.at(&cx)
        .file("BuildManifest.plist", bytes(&install_manifest), 0o666)
        .file("RestoreVersion.plist", member(restore_version), 0o644)
        .file("SystemVersion.plist", member(system_version), 0o444);
    for (component, name) in CRYPTEXES {
        let image = format!("Cryptex1,{component}OS");
        if i.install.component(&image).is_err() {
            continue;
        }
        let plain = Data::Plain(i.path(&i.install, &image)?);
        pb.at(&cx).file(&format!("{name}.dmg"), plain, 0o666);
        if *name == "os" {
            pb.add(
                &format!("{cx}/os.clone.dmg"),
                Node::Clone(format!("{cx}/os.dmg")),
                0o666,
                ROOT,
            );
        }
        for (part, ext) in [("Volume", "root_hash"), ("TrustCache", "trustcache")] {
            let m = i.path(&i.install, &format!("Cryptex1,{component}{part}"))?;
            pb.at(&cx)
                .file(&format!("{name}.dmg.{ext}"), member(&m), 0o666);
        }
    }
    let ticket = "apticket.vma2macosap.im4m";
    let personalized = personalized_ticket(i.ecid);
    pb.at(&cx)
        .file(&personalized, bytes(&i.cryptex1_ticket), 0o666)
        .file(ticket, member(cryptex1_ticket), 0o666);

    let rs = format!("{g}/restore");
    pb.at(&rs)
        .dirs("Firmware/all_flash", 0o777)
        .dirs("usr/standalone", 0o777)
        .file("BuildManifest.plist", bytes(&install_manifest), 0o666)
        .file("RestoreVersion.plist", member(restore_version), 0o666)
        .file("SystemVersion.plist", member(system_version), 0o666)
        .file(&personalized, bytes(&i.boot_manifest), 0o666)
        .file(ticket, member(restore_ticket), 0o666);
    // Each by the name the IPSW has it under.
    for component in [
        "KernelCache",
        "DeviceTree",
        "iBoot",
        "BaseSystemVolume",
        "Ap,BaseSystemTrustCache",
        "SystemVolume",
        "StaticTrustCache",
    ] {
        let m = i.path(&i.install, component)?;
        pb.at(&rs).file(&m, member(&m), 0o666);
    }
    pb.at(&rs).file(bootcaches, member(bootcaches), 0o644);
    bootability(&mut pb, &format!("{rs}/Bootability"), i.names);
    for d in [
        "App",
        "ExclaveOS",
        "Incoming/App",
        "Incoming/OS",
        "OS",
        "Rosetta",
    ] {
        pb.dirs(&format!("Cryptexes/{d}"), 0o777);
    }
    let staging = format!("staging/{boot}");
    pb.dirs(&staging, 0o755);
    pb.at(&g).dirs("var/db", 0o755);
    match i.eacs_store {
        Some(store) if i.cookie_is_linked()? => {
            let cookie = eacs_cookie(i.group, store);
            pb.file(EACS_COOKIE_AT_ROOT, Data::Bytes(cookie), 0o644);
            let link = Node::Symlink(format!("../../../{EACS_COOKIE_AT_ROOT}"));
            pb.add(&format!("{g}/{EACS_COOKIE}"), link, 0o777, ROOT);
        }
        Some(store) => {
            let cookie = eacs_cookie(i.group, store);
            pb.at(&g).file(EACS_COOKIE, Data::Bytes(cookie), 0o644);
        }
        None => {
            let cookie = migration_cookie();
            pb.at(&g).file(MIGRATION_COOKIE, Data::Bytes(cookie), 0o644);
        }
    }
    for e in &i.records {
        pb.add(&e.path, e.node.clone(), e.mode, (e.uid, e.gid));
    }

    // The main container's Recovery.
    let mut rec = Tree::default();
    rec.dirs(&boot, 0o755);
    i.boot_dir(&mut rec, &boot, &i.install, &i.boot_manifest, modes)?;
    let arm64e_base_system = "usr/standalone/firmware/arm64eBaseSystem.dmg";
    rec.add(
        &format!("{boot}/{arm64e_base_system}"),
        Node::Symlink(format!("../../../../../{arm64e_base_system}")),
        0o777,
        ROOT,
    );
    let plain = Data::Plain(base_system);
    rec.at(&g).dirs("usr/standalone/firmware", 0o777).file(
        arm64e_base_system,
        plain.clone(),
        0o666,
    );
    rec.dirs(&staging, 0o755);

    let mut update = Tree::default();
    for (d, mode) in [
        ("Controller", 0o711),
        ("Firmware", 0o755),
        ("Hardware", 0o500),
        ("db", 0o777),
    ] {
        update.dirs(d, mode);
    }
    // As a restore of macOS leaves it **[measured, 14.6.1: a Virtualization.framework restore]**.
    update.dirs("Hardware/Battery", 0o700);

    // The recoveryOS container.
    let mut recos = Tree::default();
    let dir = format!("{r}/boot/{sfr_dir}");
    recos.dirs(&dir, 0o777);
    let erase_manifest = Data::Bytes(i.erase_manifest());
    recos
        .at(&dir)
        .file("BuildManifest.plist", erase_manifest, 0o666);
    i.boot_dir(&mut recos, &dir, &i.erase, &i.sfr_manifest, (0o777, 0o666))?;
    recos.at(&dir).file(arm64e_base_system, plain, 0o666);

    let entries = |t: Tree| Content::Entries(t.entries);
    let vol = |name, role, group, content| Volume {
        name,
        role,
        uuid: Uuid::new_v4(),
        group,
        content,
    };
    let main = vec![
        vol(
            "Macintosh HD",
            Role::System,
            Some(i.group),
            Content::SealedSystem {
                image: os.clone(),
                mtree: i.path(&i.install, "Ap,SystemVolumeCanonicalMetadata")?,
                root_hash: i.path(&i.install, "SystemVolume")?,
            },
        ),
        vol("Preboot", Role::Preboot, None, entries(pb)),
        vol("Recovery", Role::Recovery, None, entries(rec)),
        vol("Update", Role::Update, None, entries(update)),
    ];
    Ok(Plan {
        isc: vec![
            vol("iSCPreboot", Role::Preboot, None, entries(isc)),
            vol("xART", Role::Xart, None, entries(Tree::default())),
            vol("Hardware", Role::Hardware, None, entries(hardware)),
            vol("Recovery", Role::Recovery, None, entries(Tree::default())),
        ],
        main,
        recovery: vec![vol("Recovery", Role::Recovery, None, entries(recos))],
    })
}

/// The BootabilityBundle, unpacked under `at` as Virtualization.framework's restore leaves it
/// **\[vz\]**: `BootabilityBundle/Restore/Bootability/*` at its root, the bundle's other files
/// under `Restore/`, and its trust cache again as `Bootability.trustcache`.
fn bootability(t: &mut Tree, at: &str, names: &[String]) {
    const PREFIX: &str = "BootabilityBundle/Restore/";
    t.add(at, Node::Dir, 0o755, BOOTABILITY_OWNER);
    let add = |t: &mut Tree, rel: &str, member: Option<&str>| {
        let mut p = at.to_owned();
        let parts: Vec<&str> = rel.split('/').filter(|s| !s.is_empty()).collect();
        for (n, part) in parts.iter().enumerate() {
            p.push('/');
            p.push_str(part);
            let last = n + 1 == parts.len();
            match member {
                Some(m) if last => t.add(
                    &p,
                    Node::File(Data::Member(m.to_owned())),
                    0o644,
                    BOOTABILITY_OWNER,
                ),
                _ => t.add(&p.clone(), Node::Dir, 0o755, BOOTABILITY_OWNER),
            }
        }
    };
    let mut names: Vec<&String> = names.iter().filter(|n| n.starts_with(PREFIX)).collect();
    names.sort();
    for name in names {
        let rest = &name[PREFIX.len()..];
        let rel = match rest.strip_prefix("Bootability/") {
            Some(r) => r.to_owned(),
            None => format!("Restore/{rest}"),
        };
        add(t, &rel, Some(name));
        if rest == "Firmware/Bootability.dmg.trustcache" {
            add(t, "Bootability.trustcache", Some(name));
        }
    }
    add(t, "Restore/Bootability/", None);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn inputs<'a>(
        bm: &'a BuildManifest,
        names: &'a [String],
        has: &'a dyn Fn(&str) -> bool,
    ) -> Inputs<'a> {
        let b = |s: &str| -> Arc<[u8]> { s.as_bytes().into() };
        Inputs {
            manifest: bm,
            has,
            names,
            install: bm.vma2_identity(crate::manifest::VARIANT_INSTALL).unwrap(),
            erase: bm.vma2_identity(crate::manifest::VARIANT_ERASE).unwrap(),
            ecid: 0x0123_4567_89ab_cdef,
            group: Uuid::from_u128(0xbf30_4653),
            boot_manifest: b("boot manifest"),
            sfr_manifest: b("sfr manifest"),
            cryptex1_ticket: b("cryptex1"),
            policy: ("P.img4".into(), b("policy")),
            policy_recovery: ("P.recovery.img4".into(), b("policy recovery")),
            recovery_os_policy: b("recovery os policy"),
            ronh: "RONH".into(),
            eacs_store: Some(Uuid::from_u128(0x2471_2d74_0861_48b6_96ce_8cf3_1423_da73)),
            records: Vec::new(),
        }
    }

    /// A manifest with a virtual Mac's install and erase identities and every component the plan
    /// reads, written from scratch.
    fn manifest() -> Vec<u8> {
        let components = [
            ("OS", "os.dmg.aea"),
            (
                "Ap,SystemVolumeCanonicalMetadata",
                "Firmware/os.dmg.aea.mtree",
            ),
            ("BaseSystem", "base.dmg.aea"),
            ("KernelCache", "kernelcache.test"),
            ("DeviceTree", "Firmware/all_flash/dt.im4p"),
            ("SystemVolume", "Firmware/os.dmg.aea.root_hash"),
            ("BaseSystemVolume", "Firmware/base.dmg.aea.root_hash"),
            ("iBoot", "Firmware/all_flash/ib.im4p"),
            ("StaticTrustCache", "Firmware/os.dmg.aea.trustcache"),
            (
                "Ap,BaseSystemTrustCache",
                "Firmware/base.dmg.aea.trustcache",
            ),
            ("Cryptex1,SystemOS", "cx-os.dmg.aea"),
            ("Cryptex1,SystemVolume", "Firmware/cx-os.dmg.aea.root_hash"),
            (
                "Cryptex1,SystemTrustCache",
                "Firmware/cx-os.dmg.aea.trustcache",
            ),
            ("Cryptex1,AppOS", "cx-app.dmg"),
            ("Cryptex1,AppVolume", "Firmware/cx-app.dmg.root_hash"),
            ("Cryptex1,AppTrustCache", "Firmware/cx-app.dmg.trustcache"),
        ];
        let ident = |variant: &str| {
            let mut m = Dictionary::new();
            for (name, path) in components {
                let mut info = Dictionary::new();
                info.insert("Path".into(), Value::String(path.into()));
                let mut c = Dictionary::new();
                c.insert("Digest".into(), Value::Data(vec![1; 48]));
                c.insert("Info".into(), Value::Dictionary(info));
                m.insert(name.into(), Value::Dictionary(c));
            }
            let mut info = Dictionary::new();
            info.insert("DeviceClass".into(), Value::String("vma2macosap".into()));
            info.insert("Variant".into(), Value::String(variant.into()));
            let mut d = Dictionary::new();
            d.insert("ApChipID".into(), Value::String("0xFE00".into()));
            d.insert("ApBoardID".into(), Value::String("0x20".into()));
            d.insert("Info".into(), Value::Dictionary(info));
            d.insert("Manifest".into(), Value::Dictionary(m));
            Value::Dictionary(d)
        };
        let mut root = Dictionary::new();
        root.insert("ProductVersion".into(), Value::String("99.1".into()));
        root.insert("ProductBuildVersion".into(), Value::String("99A1".into()));
        root.insert("ManifestVersion".into(), Value::Integer(1.into()));
        root.insert(
            "BuildIdentities".into(),
            Value::Array(vec![
                ident(crate::manifest::VARIANT_ERASE),
                ident(crate::manifest::VARIANT_INSTALL),
            ]),
        );
        xml_plist::to_xml(&Value::Dictionary(root))
    }

    fn names() -> Vec<String> {
        [
            "BootabilityBundle/Restore/Bootability/BootabilityBrain.framework/Resources",
            "BootabilityBundle/Restore/Bootability/System/Library/CoreServices/RestoreVersion.plist",
            "BootabilityBundle/Restore/BuildManifest.plist",
            "BootabilityBundle/Restore/Firmware/Bootability.dmg.trustcache",
            "BootabilityBundle/Restore/Restore.plist",
        ]
        .iter()
        .map(|s| (*s).to_owned())
        .collect()
    }

    fn by_path(v: &Volume) -> std::collections::BTreeMap<String, Entry> {
        match &v.content {
            Content::Entries(e) => e.iter().map(|e| (e.path.clone(), e.clone())).collect(),
            _ => Default::default(),
        }
    }

    /// Where the VM keeps its Data volume: the cookie of macOS's migration and not EACS's, which
    /// would erase the volume, and the restore's own cookie over one the old Preboot held.
    #[test]
    fn a_kept_data_volume_is_migrated_and_not_erased() {
        let bm = BuildManifest::parse(&manifest()).unwrap();
        let names = names();
        let has = |_: &str| true;
        let mut i = inputs(&bm, &names, &has);
        i.eacs_store = None;
        let g = i.group.to_string().to_uppercase();
        let old = |path: &str| Entry {
            path: format!("{g}/{path}"),
            node: Node::File(Data::Bytes(b"old".as_slice().into())),
            mode: 0o600,
            uid: 0,
            gid: 0,
        };
        i.records = vec![old(MIGRATION_COOKIE), old("var/db/AllUsersInfo.plist")];
        let pb = by_path(&plan(&i).unwrap().main[1]);
        assert!(!pb.contains_key(&format!("{g}/{EACS_COOKIE}")));
        assert!(pb.contains_key(&format!("{g}/var/db/AllUsersInfo.plist")));
        let e = &pb[&format!("{g}/{MIGRATION_COOKIE}")];
        assert_eq!((e.mode, e.uid, e.gid), (0o644, 0, 0));
        let Node::File(Data::Bytes(b)) = &e.node else {
            panic!("{:?}", e.node)
        };
        let v = Value::from_reader_xml(&b[..]).unwrap();
        let mode = v.as_dictionary().unwrap().get("MigrationMode");
        assert_eq!(mode, Some(&Value::Integer(0.into())));
    }

    /// No Data volume, and the cookie that has the first boot make it by EACS, naming the group
    /// and the main container's partition as the obliterator read them **\[measured\]**.
    #[test]
    fn the_data_volume_is_left_to_eacs_by_the_cookie() {
        let bm = BuildManifest::parse(&manifest()).unwrap();
        let names = names();
        let has = |_: &str| true;
        let i = inputs(&bm, &names, &has);
        let cookie = format!("{}/{EACS_COOKIE}", i.group.to_string().to_uppercase());
        let p = plan(&i).unwrap();
        let roles: Vec<_> = p.main.iter().map(|v| v.role).collect();
        assert_eq!(
            roles,
            [Role::System, Role::Preboot, Role::Recovery, Role::Update]
        );
        assert_eq!(p.main[0].group, Some(i.group), "the system keeps its group");
        let pb = by_path(&p.main[1]);
        // At Preboot's root, which `mobile_obliterator` clears whatever it can't delete of the
        // group's directory, and found through a link where the guest looks for it.
        let target = Node::Symlink("../../../.com.apple.eacs".into());
        assert_eq!(pb[&cookie].node, target);
        let e = &pb[EACS_COOKIE_AT_ROOT];
        assert_eq!((e.mode, e.uid, e.gid), (0o644, 0, 0));
        let Node::File(Data::Bytes(b)) = &e.node else {
            panic!("{:?}", e.node)
        };
        assert_eq!(&b[..], &eacs_cookie(i.group, i.eacs_store.unwrap())[..]);
        let v = Value::from_reader_xml(&b[..]).unwrap();
        let d = v.as_dictionary().unwrap();
        assert_eq!(d.get("MigrationMode"), Some(&Value::Integer(2.into())));
        let o = d
            .get("MobileObliterationOptions")
            .and_then(Value::as_dictionary)
            .unwrap();
        let s = |k: &str| o.get(k).and_then(Value::as_string).unwrap().to_owned();
        assert_eq!(s("ObliterationType"), "ObliterateDataPartition");
        assert_eq!(
            s("PreservedVolumeGroupUUID"),
            "00000000-0000-0000-0000-0000BF304653"
        );
        assert_eq!(
            s("boot-physical-store-UUID"),
            "24712D74-0861-48B6-96CE-8CF31423DA73"
        );
        assert_eq!(o.get("DisplayProgressBar"), Some(&Value::Boolean(true)));
        // Under the group's `var`, Preboot holds only the cookie and its directories.
        let var = format!("{}/var", i.group.to_string().to_uppercase());
        assert_eq!(pb.keys().filter(|k| k.starts_with(&var)).count(), 3);
    }

    /// An older macOS than 27 gets the cookie itself where it looks for it, and no link.
    #[test]
    fn an_older_macos_gets_the_eacs_cookie_and_no_link() {
        let text = String::from_utf8(manifest()).unwrap();
        for (version, linked) in [("14.6.1", false), ("26.7.2", false), ("27.0.1", true)] {
            let text = text.replace(
                "<string>99.1</string>",
                &format!("<string>{version}</string>"),
            );
            let bm = BuildManifest::parse(text.as_bytes()).unwrap();
            assert_eq!(bm.product_version().unwrap(), version);
            let names = names();
            let has = |_: &str| true;
            let i = inputs(&bm, &names, &has);
            let pb = by_path(&plan(&i).unwrap().main[1]);
            let at = &pb[&format!("{}/{EACS_COOKIE}", i.group.to_string().to_uppercase())];
            assert_eq!(matches!(at.node, Node::Symlink(_)), linked, "{version}");
            assert_eq!(pb.contains_key(EACS_COOKIE_AT_ROOT), linked, "{version}");
        }
    }

    #[test]
    fn the_plan_lays_out_vzs_volumes() {
        let bm = BuildManifest::parse(&manifest()).unwrap();
        let names = names();
        let has = |_: &str| true;
        let p = plan(&inputs(&bm, &names, &has)).unwrap();
        let roles = |v: &[Volume]| v.iter().map(|v| (v.name, v.role)).collect::<Vec<_>>();
        assert_eq!(
            roles(&p.isc),
            [
                ("iSCPreboot", Role::Preboot),
                ("xART", Role::Xart),
                ("Hardware", Role::Hardware),
                ("Recovery", Role::Recovery)
            ]
        );
        assert_eq!(
            roles(&p.main),
            [
                ("Macintosh HD", Role::System),
                ("Preboot", Role::Preboot),
                ("Recovery", Role::Recovery),
                ("Update", Role::Update)
            ]
        );
        let g = "00000000-0000-0000-0000-0000BF304653";
        assert_eq!(p.main[0].group.unwrap().to_string().to_uppercase(), g);

        let pb = by_path(&p.main[1]);
        let h = hash_name(b"boot manifest");
        assert_eq!(
            pb[&format!("{g}/boot/active")].node,
            Node::File(Data::Bytes(h.clone().into_bytes().into()))
        );
        let k =
            &pb[&format!("{g}/boot/{h}/System/Library/Caches/com.apple.kernelcaches/kernelcache")];
        assert!(
            matches!(&k.node, Node::File(Data::Stitched { component, .. }) if component == "KernelCache")
        );
        assert_eq!(k.mode, 0o644);
        // Each boot directory's root hash is the seal's, stitched to its own manifest.
        let sfr = hash_name(b"sfr manifest");
        let r = RECOVERY_GROUP.to_string().to_uppercase();
        for (v, dir, manifest) in [
            (&p.main[1], format!("{g}/boot/{h}"), "boot manifest"),
            (&p.main[2], format!("{g}/boot/{h}"), "boot manifest"),
            (&p.recovery[0], format!("{r}/boot/{sfr}"), "sfr manifest"),
        ] {
            let e = &by_path(v)[&format!("{dir}/usr/standalone/firmware/root_hash.img4")];
            assert_eq!(
                e.node,
                Node::File(Data::SealedRootHash {
                    manifest: manifest.as_bytes().into()
                }),
                "{} {dir}",
                v.name
            );
        }
        assert_eq!(
            pb[&format!("{g}/cryptex1/current/os.clone.dmg")].node,
            Node::Clone(format!("{g}/cryptex1/current/os.dmg"))
        );
        for dir in ["cryptex1/current", "restore"] {
            assert!(pb.contains_key(&format!(
                "{g}/{dir}/apticket.vma2macosap.123456789ABCDEF.im4m"
            )));
            assert!(!pb.contains_key(&format!(
                "{g}/{dir}/apticket.vma2macosap.0123456789ABCDEF.im4m"
            )));
        }
        // Every entry's parent comes before it.
        for v in p.isc.iter().chain(&p.main).chain(&p.recovery) {
            if let Content::Entries(e) = &v.content {
                let mut seen = BTreeSet::new();
                for x in e {
                    if let Some((parent, _)) = x.path.rsplit_once('/') {
                        assert!(seen.contains(parent), "{} before its parent", x.path);
                    }
                    seen.insert(x.path.clone());
                }
            }
        }

        let isc = by_path(&p.isc[0]);
        assert_eq!(isc[&format!("{g}/LocalPolicy/P.img4")].mode, 0o666);
        let sfr = hash_name(b"sfr manifest");
        assert_eq!(isc["SystemRecovery/RONH"].node, Node::Symlink(sfr.clone()));
        assert!(
            isc.contains_key("3D3287DE-280D-4619-AAAB-D97469CA9C71/LocalPolicy/RONH.recovery.img4")
        );
        let recos = by_path(&p.recovery[0]);
        assert_eq!(
            recos[&format!(
                "3D3287DE-280D-4619-AAAB-D97469CA9C71/boot/{sfr}/System/Library/Caches/apticket.der"
            )]
                .mode,
            0o666
        );
    }

    #[test]
    fn the_images_copied_whole_are_those_the_plan_places() {
        let bm = BuildManifest::parse(&manifest()).unwrap();
        let names = names();
        let has = |_: &str| true;
        let i = inputs(&bm, &names, &has);
        let p = plan(&i).unwrap();
        let mut placed: Vec<String> = [&p.isc, &p.main, &p.recovery]
            .into_iter()
            .flatten()
            .flat_map(|v| match &v.content {
                Content::Entries(e) => e.clone(),
                _ => Vec::new(),
            })
            .filter_map(|e| match e.node {
                Node::File(Data::Plain(m)) => Some(m),
                _ => None,
            })
            .collect();
        placed.sort();
        let mut copied = copied_images(&i.install).unwrap();
        copied.sort();
        assert_eq!(placed, copied);
        assert_eq!(copied.iter().filter(|m| *m == "base.dmg.aea").count(), 2);
    }

    #[test]
    fn the_bootability_bundle_unpacks_as_vzs() {
        let mut t = Tree::default();
        bootability(&mut t, "r/Bootability", &names());
        let got: Vec<(String, bool, (u32, u32))> = t
            .entries
            .iter()
            .map(|e| (e.path.clone(), e.node == Node::Dir, (e.uid, e.gid)))
            .collect();
        let want = [
            ("r/Bootability", true),
            ("r/Bootability/BootabilityBrain.framework", true),
            ("r/Bootability/BootabilityBrain.framework/Resources", false),
            ("r/Bootability/System", true),
            ("r/Bootability/System/Library", true),
            ("r/Bootability/System/Library/CoreServices", true),
            (
                "r/Bootability/System/Library/CoreServices/RestoreVersion.plist",
                false,
            ),
            ("r/Bootability/Restore", true),
            ("r/Bootability/Restore/BuildManifest.plist", false),
            ("r/Bootability/Restore/Firmware", true),
            (
                "r/Bootability/Restore/Firmware/Bootability.dmg.trustcache",
                false,
            ),
            ("r/Bootability/Bootability.trustcache", false),
            ("r/Bootability/Restore/Restore.plist", false),
            ("r/Bootability/Restore/Bootability", true),
        ];
        let want: Vec<(String, bool, (u32, u32))> = want
            .iter()
            .map(|(p, d)| ((*p).to_owned(), *d, (501, 20)))
            .collect();
        assert_eq!(got, want);
    }
}
