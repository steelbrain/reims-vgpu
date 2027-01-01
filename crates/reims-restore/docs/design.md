# reims-restore: design

reims-restore installs macOS from an IPSW onto an arm64 VM's disk, as a restore by
Virtualization.framework (VZ) does, and writes the disk itself: it reads the IPSW where it lies,
asks Apple's signing server (TSS) for the VM's tickets, and lays out the GPT, the three APFS
containers and NVRAM as a fresh VZ restore leaves them. No VM runs, and none of Apple's code: no
AVPBooter, iBoot, restore OS or ASR. It is plain file I/O and HTTPS, so it runs on any host,
arm64 Linux and macOS among them. What it copies onto the disk is the IPSW's own files (the
system volume, the boot objects, the cryptexes, BaseSystem), as an install does.

The result is the raw disk image, the auxiliary storage (`aux.img`) and the ECID. A guest boots
from them under QEMU's `vmapple` on Ambrosia; its first boot makes the Data volume and resets the
VM ("The Data volume, by EACS").

Facts tagged **[vz]** come from guests VZ installed: a fresh 27.2.1 (26B131) restore, never
booted, and the set-up 14.6.1, 15.6.1, 26.6.2 and 27.0.1 guests, all read through APFS clones or
read-only attachments. **[ipsw]** facts come from the IPSWs' manifests, of 14.6.1 (23G93), 15.6.1
(24G90), 26.6.2 (25G83), 27.0.1 (26A434) and 27.2.1 (26B131). **[measured]** facts come from runs
on this project's hosts, named where they are. Nothing from an IPSW or a guest is committed: the
tests use inputs written from scratch.

## Not goals

- **Booting under VZ.** The auxiliary storage's firmware region, where VZ's boot ROM finds the
  personalized LLB, stays empty, and the LocalPolicies are signed by our key, not Apple's
  hacktivation key. VZ can't boot our disks; Ambrosia can.
- **In-guest updates that patch the system volume.** Its seal is ours, not Apple's ("The system
  volume's seal"), so a delta update, which checks the running seal against Apple's, doesn't
  apply.
- **Software-update zips.** Their OS comes as file archives, not an APFS image, and their
  recoveryOS as another asset. IPSWs of every supported release stay on Apple's CDN.

## The steps

1. Read the IPSW's `BuildManifest.plist` and pick the virtual Mac's identities (`vma2macosap`):
   `macOS Customer` for the install, `Customer Erase Install (IPSW)` for the SFR manifest.
2. Check the VM's directory and the disk's size (at least 32 GiB); once the OS image is open,
   the space free.
3. Draw the VM's ECID (unless given), the AP nonce, the seven policy nonces and the disk's and
   volume group's UUIDs.
4. Ask TSS for the tickets ("Tickets").
5. Write the GPT, the three containers and their volumes ("The disk"), signing the LocalPolicies
   ("The LocalPolicy").
6. Write NVRAM and the ean storage into the auxiliary storage ("The auxiliary storage", "The
   ean storage").
7. Flush and move the files into place ("Failure handling").

## The disk

512-byte sectors, a protective MBR and a GPT of 128 entries of 128 bytes at LBA 2, with its
backup at the end. Three partitions, all attributes 0, every GUID random **[vz]**:

| # | type | name | where |
|---|---|---|---|
| 1 | `69646961-6700-11AA-AA11-00306543ECAC` | `iBootSystemContainer` | LBA 40, 500 MiB |
| 2 | `7C3457EF-0000-11AA-AA11-00306543ECAC` | `Container` | from the first's end to the third |
| 3 | `52637672-7900-11AA-AA11-00306543ECAC` | `RecoveryOSContainer` | 5 GiB less 40 KiB, ending 7 LBAs before the last usable one |

Every reference guest has this layout on its 64 GiB disk, LBA for LBA. On other sizes the first
and third partitions keep their places from each end (`gpt.rs`).

Each partition holds one APFS container (4 KiB blocks), its volumes unencrypted and
case-insensitive. A fresh restore has these, in this order **[vz]**:

- **iBootSystemContainer:** iSCPreboot (role Preboot), xART (role xART, empty), Hardware (role
  Hardware) and Recovery (role Recovery, empty). iSCPreboot holds:
  - `/<G>/LocalPolicy/<LPNH>.img4` and `<LPNH>.recovery.img4`, the macOS LocalPolicies ("The
    LocalPolicy");
  - `/3D3287DE-280D-4619-AAAB-D97469CA9C71/LocalPolicy/<RONH>.recovery.img4`, the recoveryOS
    container's LocalPolicy, which TSS signs;
  - `/SFR/current/` and `/SystemRecovery/<SFR hash>/`, each with the SFR manifest
    (`apticket.der`), `bootcaches.plist`, `RestoreVersion.plist` and `SystemVersion.plist`.

  Hardware holds the directories `FactoryData/System/Library/Caches/com.apple.factorydata` and
  `MobileActivation`; VZ's restore also leaves the logs of an activation request there, which
  this one doesn't make.
- **Container:** `Macintosh HD` (role System), Preboot, Recovery and Update. The system volume
  is in the volume group G, whose UUID the Data volume the first boot makes takes ("The Data
  volume, by EACS"). There is no VM volume: the first boot makes it too.
  - **The system volume** is the IPSW's OS image's volume, sealed by reims-apfs with its own
    node layout, so its root hash is ours, not the one the IPSW's signed `root_hash` carries
    ("The system volume's seal"). Its snapshot is `com.apple.os.update-<root hash>`.
  - **Preboot**, under `/<G>/`:
    - `boot/active`, the boot directory's name, and `boot/<H>/`, where H is the boot manifest's
      SHA-384 in upper-case hex: `System/Library/Caches/apticket.der` (the boot manifest), the
      kernel collection (`System/Library/Caches/com.apple.kernelcaches/kernelcache`), and
      `usr/standalone/firmware/{devicetree,root_hash,base_system_root_hash,iBoot}.img4` and
      `FUD/{StaticTrustCache,BaseSystemTrustCache}.img4`, each the IPSW's IM4P stitched to the
      boot manifest, except `root_hash.img4`, whose IM4P is ours ("The system volume's seal");
    - `cryptex1/current/`: the cryptexes' images (`os.dmg`, its clone `os.clone.dmg`, `app.dmg`
      and, where the build has it, `rosetta.dmg`) with their `.root_hash` and `.trustcache`, the
      Cryptex1 ticket (`apticket.vma2macosap.<ECID>.im4m`, the ECID in upper-case hex with no
      leading zeros, the name the guest looks for: a padded name stops its boot at "missing
      personalized manifest in full security" **[measured]**), the IPSW's unpersonalized one beside
      it, `BuildManifest.plist`, `RestoreVersion.plist` and `SystemVersion.plist`;
    - `restore/`: the restore bundle, `BuildManifest.plist`, both tickets, the restore kernel,
      device tree and iBoot IM4Ps, the images' `.root_hash` and `.trustcache`, the
      BootabilityBundle unpacked, `RestoreVersion.plist`, `SystemVersion.plist` and
      `usr/standalone/bootcaches.plist`;
    - `System/Library/CoreServices/boot.efi`, empty.

    The volume's root also holds empty `staging` and `Cryptexes` directories.
  - **Recovery**: `/<G>/boot/<H>/` with the same stitched objects, and
    `/<G>/usr/standalone/firmware/arm64eBaseSystem.dmg`, the IPSW's BaseSystem, which the boot
    directory links to.
  - **Update**: the directories `Firmware`, `Hardware`, `Hardware/Battery`, `Controller` and
    `db`, as a restore of macOS leaves them.
  - **Data**: none. The guest's first boot makes it by EACS, from the system volume's data
    template, and Preboot holds the cookie that asks for that ("The Data volume, by EACS").
- **RecoveryOSContainer:** one Recovery volume: `/3D3287DE-280D-4619-AAAB-D97469CA9C71/boot/<SFR
  hash>/` with `BuildManifest.plist`, the SFR manifest, the stitched objects and
  `arm64eBaseSystem.dmg`.

What Ambrosia reads of this, to boot: the GPT; the main container's system volume (for G); in
Preboot, `boot/active` and the boot directory's objects; in iSCPreboot, the one policy in
`/<G>/LocalPolicy/` that isn't the recovery one, and `/SFR/current/apticket.der`; and NVRAM.
Each of those files is written plain, with no compression: Ambrosia's reader has no decmpfs.

### Writing the containers

`reims-apfs`'s writer (`apfs/src/write/`) forms each container in one transaction, as a freshly
formatted container is before anything mounts it: one checkpoint, empty free queues, the space
manager's main device marking every block it places as used, and every other block left zero, so
a file destination stays sparse. Where the checkpoint areas, the space manager's internal pool and
its bitmap ring go follows from the block count by `newfs_apfs`'s own sizing
(`write/geometry.rs`), checked against containers `diskutil` formatted at 500 MiB, 5 GiB, 60 GiB
and 256 GiB **[measured]**. `ferrosys`, which formats containers to the same layout, is a test
oracle only: it cannot write a sealed volume, and a container holding one cannot be handed to it.

A container records the most volumes it may hold (`nx_max_file_systems`), and the size alone
gives one per 512 MiB: 1 for the 500 MiB iBootSystemContainer, which holds four. A reader takes
only that many of the superblock's volume slots (this crate's reader, given a 500 MiB container
of four volumes sized by the default, listed one **[measured]**), so the writer gives each
container at least as many slots as it holds volumes, and sizes the checkpoint data area, which
grows with that count, from the same figure.

Each volume records a meta-crypto state, the one an unencrypted volume carries (version 5,
class 6), and in it an OS version: the restored build's, as a restore of macOS leaves it
(`write::key_os_version`; `23G93` is `0x1747005d`, the major number, the letter and the number in
the low half) **[measured, 14.6.1: a Virtualization.framework restore]**.

## The system volume's seal

The kernel mounts the system volume only if its sealed root hash equals the one the boot hands it:
Ambrosia unpacks the boot directory's `root_hash.img4` and passes its payload alone, the IM4P's
contents without the manifest, as `/chosen/system-volume-auth-blob`, and names the root snapshot
`com.apple.os.update-<hex of payload bytes 16..48>` (Ambrosia's `tree.rs`). Nothing on that path
checks the payload against the boot manifest's `isys` digest. So this restore seals the volume with
reims-apfs's own node layout and writes its own `root_hash.img4`: an IM4P tagged `isys` whose
payload has the IPSW's layout (208 bytes on 27.2.1 **[ipsw]**: the `u64` 2, the `u32` 1, the
`u32` 0x20, then three 32-byte hashes each followed by 32 zero bytes), the volume's root hash
first. The boot manifest stays the one TSS signed; its `isys` digest names Apple's root hash
IM4P, not ours, which nothing reads under Ambrosia. Reproducing Apple's seal byte for byte would
need the kernel's own B-tree node builder (reims-apfs's notes); a seal of our own needs only a
valid one.

Open: what the payload's second and third hashes are, and whether the kernel reads them; and
whether the kernel's root hash validation has a check of its own beyond the payload (Ambrosia's
lane reads it).

The cost: an in-guest update that patches the system volume (a delta) checks the running seal
against Apple's root hash, so it wouldn't apply to our seal. No update gets that far: Software
Update personalizes the new release before its download, and for that begins a local policy nonce
update, which the boot policy kext refuses ("The LocalPolicy" below). In a 26.6.2 guest both the
delta to 26.7.5 and the full update to 27.3.1 stop there ("failed to generate boot policy nonce",
MobileSoftwareUpdateErrorDomain 1260), and the guest restarts as it was **[measured]**.

## Tickets

TSS signs four, each bound to the ECID (`tss.rs`):
- the boot manifest, from the install identity, with the AP nonce (its `BNCH`) and VZ's SEP nonce,
  20 bytes of 0xAA (`snon`);
- the SFR manifest, from the erase identity, with the same nonces;
- the Cryptex1 ticket, with the AP nonce as `Cryptex1,Nonce` in nonce domain 0. Its `cnch` equals
  the boot manifest's `BNCH`, as on a fresh VZ restore **[vz]**;
- the recoveryOS container's LocalPolicy, with `Ap,NextStageIM4MHash` the SFR manifest's
  SHA-384, `Ap,RecoveryOSPolicyNonceHash` the SHA-384 of the fifth policy nonce, and
  `Ap,VolumeUUID` 3D3287DE-280D-4619-AAAB-D97469CA9C71.

The unpersonalized Cryptex1 and restore tickets are the IPSW's own files.

## The LocalPolicy

The macOS LocalPolicy (`policy.rs`) is the LocalPolicy IM4P (`lpol`, version `1.0`, payload one
zero byte) stitched to a manifest whose MANP holds, on a fresh VZ restore of 27.2.1 **[vz]**:

| property | value |
|---|---|
| `BORD`, `CHIP`, `SDOM`, `ECID` | the board, chip, security domain and ECID |
| `CEPO` | 1 |
| `CPRO`, `CSEC`, `lobo`, `hrlp` | true |
| `love` | the OS's version as the boot manifest's `love` carries it, e.g. `26.2.131.0.0,0` |
| `lpnh`, `rpnh` | the SHA-384 of the second and the first policy nonce |
| `nsih` | the boot manifest's SHA-384 |
| `spih` | the Cryptex1 ticket's SHA-384 |
| `stng` | 1 |
| `vuid` | the volume group's UUID, 16 bytes |
| `kuid` | the KEK group's UUID, 16 zero bytes, from macOS 27.3 (27.2.1's restore writes none) |

and an `lpol` object with the IM4P's SHA-384 (`DGST`) and `EKEY` true. The recoveryOS policy beside
it has `rolp` true in place of `hrlp`, `spih` and `stng`. Each is named for its `lpnh` in upper-case
hex. `kuid` is there because Apple's restore writes it: a 27.3.1 guest whose policies had none
booted, and its users had their secure tokens and were volume owners **[measured]**: what an
upgraded VM's users need for both is the Data volume's keybag ("Upgrading a VM"). `bputil -d` can't
decode the policies of any VM restored here, with `kuid` or without, 26.6.2's among them
**[measured]**; it may be that it checks them against Apple's own certificates, which are not the
ones these are signed with **[inferred]**.

VZ's restore OS signs these with a key built into Apple's restore OS, whose chain is `img4 test
secp384r1 Root Certificate Authority`, then `Hacktivation secp384r1 Intermediate Certificate`,
then `Hacktivation secp384r1 Leaf Certificate`; the manifest carries the intermediate and the leaf.
The signature is ECDSA P-384 with SHA-384 over the MANB `SET` **[vz]**. The 27.2.1 kernel checks
it at boot: a policy with one signature byte flipped panics (`boop.c:7620`) **[measured by
Ambrosia's lane]**.

That key is Apple's alone, so the restore signs with the project's own P-384 chain and has
Ambrosia swap the kernel's anchors for it (`anchors.rs`). The kernel (AppleImage4) anchors a
policy's chain on the img4 test root, which kexts of the boot kernel collection embed byte for
byte: `com.apple.security.AppleVPBootPolicy` and `com.apple.security.AppleImage4`, which runs the
check, on every release, and `com.apple.security.Image4` as well on 27.0.1 and 27.2.1, whose
collections are the first to have that kext (14.6.1, 15.6.1 and 26.6.2 don't) **[ipsw]**. The
root, intermediate and leaf are the same lengths on all five, and so is the key's offset. The
boot policy kext also
holds the Hacktivation intermediate and leaf, and a copy of the leaf's public key 84 bytes past
the leaf's end. The kexts keep these as runs of DER walked by length, so each of the project's
certificates is exactly as long as the one it stands in for (610, 833 and 825 bytes on 27.2.1
**[ipsw]**): a private, non-critical filler extension takes up the difference, and the serial is
drawn again until the signature's length lands it. The root is self-signed with `CA:TRUE`; the
intermediate and the leaf are `CA:FALSE` with digitalSignature, nonRepudiation, keyEncipherment
and dataEncipherment, and carry the guest's own img4 extension (1.2.840.113635.100.6.1.15)
verbatim. The policy's manifest keeps its MANB as it is and is signed with the project's leaf,
the intermediate and the leaf in its chain.

The restore reads all of the guest's side from the IPSW's own boot kernel collection
(`kernelcache.rs`: the install identity's `KernelCache`, decompressed, read as a Mach-O file set,
each kext by its `LC_FILESET_ENTRY`), the one Ambrosia loads from Preboot, and finds the anchors
by their shape: the one chain in the boot policy kext's `__TEXT,__const` whose two lower
certificates carry the img4 extension, and its root in each other entry that holds it. It
writes a `Kernel > Patch` entry for each anchor (six on 27, five before it) to Ambrosia's
configuration bundle beside the disks (`config.cpio`, a `newc` cpio of `config.plist`; Ambrosia
passes over other cpio forms): the boot policy kext's intermediate, leaf, leaf key and root,
then the root in each other kext, each expecting one replacement over the kext's segments but
`__LINKEDIT`, so a count that differs stops the boot.
The restore checks each count first, the key's once the leaf is replaced, and fails on any it
doesn't expect. Apple's certificates go only into that VM's bundle, as the patches' `Find`. The
kernel's two production roots, which anchor Cryptex1 tickets and firmware, are left alone: those
still need Apple's signatures. With the swap, the 27.2.1 kernel checks the policy's signature
and its bindings (`nsih`, the nonces, the Cryptex1 ticket) as it would Apple's, with SIP on
**[measured by Ambrosia's lane]**; patching out the check itself (`boop.c:7620`) proved
infeasible there.

Without the bundle the kernel refuses the policy, and the VM restarts without end behind a black
screen: 15.6.1 reset itself in its kernel's first seconds **[measured]**. So where the file is
gone, `reims-ctl start` has it made again from the disk (`own_patches.rs`). The kernel collection on
Preboot gives what the patches replace, and the policy in iSCPreboot the intermediate and the leaf
they put there: their serials are random, and the kernel holds both as the policy carries them. The
root is made anew, as nothing on the disk holds it. 15.6.1 came to its login window with a bundle
made so **[measured]**. A policy signed with Apple's key, as Virtualization.framework's restore
leaves it, says that the VM needs no bundle.

The guest can't keep such a policy through a change of its own (`policy_nonce.rs`). At the first
account (opendirectoryd's PlistFile module, when AppleVPKeyStore reports no owners), and at any
later LocalPolicy change, the guest begins a local policy nonce update, decodes the current
policy in libbootpolicy to re-sign it for the new nonce, and ends the update, which blesses the
new nonce and removes the policies named for the old, on 27.0.1 and 27.2.1.
libbootpolicy checks the policy's chain against Apple's roots alone (production, QA and the
Hacktivation one), compiled into it in the OS cryptex's dyld shared cache, which the project
can't change; it skips a policy it can't decode, the update still ends, and the next boot stops
in Ambrosia with no policy **[measured, 27.2.1]**. So the bundle also has Ambrosia make the boot
policy kext refuse every local nonce update at its start, as it refuses one while another,
uninterruptible, runs: the first `b.ne` of the update's state checks becomes a `nop`, the update's
first step fails ("Nonce creation failed: 16" in the guest's log), and nothing is rolled or
removed. The restore finds the checks by their shape in the boot policy kext of the IPSW's own
collection (one place on each of the five releases **[ipsw]**), checks their 24 bytes occur once
in the kext, and writes the patch after the anchors', expecting one replacement. The guest then
never records its first owner in the policy (the first unlock verifier and KEK group), and any
later policy change, an in-guest update's or Startup Security's, fails at once rather than
losing the next boot. On 27.2.1 the policy survives the first account and two restarts with SIP
on, and the same disk without the patch loses it at the first restart **[measured]**.

The chain's keys are the project's, built in (`keys/project-{root,intermediate,leaf}.key`, made
once by `keys/make.sh`, `anchors::Keys::project`): the root and the intermediate sign each
install's certificates at its release's lengths, and the leaf signs its policies. The private
halves are committed: whoever can write a VM's disk can write its NVRAM and its bundle too, so a
key per VM, or a secret one, would protect nothing, and the trust comes from the anchor swap, as
the guest's own comes from Apple's Hacktivation key, which every restore OS carries.

## The auxiliary storage

`aux.img.trimmed` is the 32 MiB QEMU attaches; `aux.img` is the same behind VZ's 16 KiB header
(bytes `a5 d5 b3 fe 97 ad 1d 27`, then u32 2 at +0x8 and u32 1 at +0x10, little-endian)
**[vz]**. Its regions are listed in the device tree's `/product/util` `regions`: (id, offset,
size) triples, the same in every supported release **[ipsw]**:

| id | offset | size | what |
|---|---|---|---|
| 1 | 0 | 10 MiB | |
| 2 | 0xA00000 | 1 MiB | NVRAM |
| 3 | 0xB00000 | 5 MiB | |
| 7 | 0x1000000 | 4 KiB | |
| 4 | 0x1001000 | 5 MiB less 4 KiB | |
| 5 | 0x1500000 | 5 MiB | |
| 6 | 0x1A00000 | 6 MiB | the ean storage |

The restore writes regions 2 and 6 (`aux_storage.rs`). In VZ's guests region 7 starts `UMPv`,
u32 1, then u32 3 (14.6.1 to 26.6.2) or 4 (27.0.1, 27.2.1) **[vz]**; the restore leaves it empty.

NVRAM is two banks of 512 KiB, each a 32-byte header (a CHRP partition header named `nvram`, then
the Adler-32 of the bank from +0x14 at +0x10, and the generation at +0x14) and two CHRP
partitions: `common` from 0x20 and `system` from 0x60000. Entries are `name=value`, NUL-ended; a
value's runs of up to 127 zero or 0xFF bytes are kept as 0xFF and the run's length, its top bit
set for 0xFF. A fresh VZ restore leaves **[vz]**:
- in `common`: `restore-perform-shutdown=SHUTDOWN`, `restore-outcome=initial_engine_success`;
- in `system`: `auto-boot=true`; `boop-storage-nonces`, seven 16-byte policy nonces (the SHA-384
  of the first is the macOS policy's `rpnh`, of the second its `lpnh`, of the fifth the recoveryOS
  container's policy's `ronh`); `boop-storage-misc`, 24 bytes with 1 at 0, 1 and 12;
  `boot-volume`, the main partition's type and GUID (each in GPT's byte order, read as one
  big-endian number) and G, joined by colons; an empty `boot-args`; `bootdelay=0`.

Both banks are written alike, the first with the higher generation.

## The ean storage

Region 6 is where the kernel's keystore keeps its xART entries: the device tree's `/defaults`
holds `ean-storage-present` and `has-xart` **[ipsw]**. A fresh VZ restore leaves in it
**[vz]**:
- a header: u32 1 at 0, 0xEAEAEAEA at 4, the number of entries at 8, the region's size
  (0x600000) at 0xC, and the end of the last entry's slot at 0x10;
- entries of 0x18 bytes from 0x1EC: the tag as a little-endian fourcc (its letters reversed on
  disk), the slot's offset and length, `field_0c`, the CRC-32 of the whole slot, and a zero;
- the CRC-32 of the first 0xFFC bytes at 0xFFC;
- slots from 0x1000, each whole 4 KiB pages: `aptk` (`field_0c` 1), the SFR manifest, then the
  guest's `xrtP` (5) and `xrtC` (6), a page each.

The restore writes the header and `aptk`. Left empty, every write the guest makes there fails
("AppleVirtualPlatformXART failed to eanWrite proposed (e00002bc)"), the keystore never makes its
D-key ("D-key is not set yet, cant derive M-key"), and the keys it would wrap with it can't be
made **[measured]**. With `aptk` alone, 14.6.1's keystore makes the D-key and the M-key and adds
`xrtC` and `xrtP` after `aptk`, a page each, raising the count to 3 and the end to 0x5000, with
`field_0c` 8 for both **[measured]**. What `field_0c` means is not known.

## The Data volume, by EACS

Every release's first boot makes its Data volume itself (`plan::eacs_cookie`), for two
reasons:
- The guest's keystore makes its D-key, under which an encrypted volume's keys are wrapped, only
  when EACS (erase all content and settings) makes Data. A 15.6.1, 26.6.2 or 27.0.1 VM restored
  with Data unencrypted, as Virtualization.framework's restores of 15.6.1 and later leave it
  **[vz]**, logs "no D-key present" and "D-key is not set yet, cant derive key" at every boot.
  FileVault still turns on in System Settings, which Setup Assistant offers at every first boot,
  but `fdesetup authrestart` is refused ("AKS failed to prepare for authrestart, error =
  0xe00002e6"), and the next boot can't unwrap Data's key ("kek failed to unwrap vek;
  mix-n-match?", "Failed to unwrap metadata crypto state"), shows no unlock screen and never
  reaches macOS **[measured, 26.6.2 and 27.0.1]**.
- macOS 14's kernel refuses an unencrypted Data volume: its first boot panics, "unencrypted data
  volume is not allowed" (`apfs_vfsops.c:2276`), in the BaseSystem environment before macOS
  **[measured]**. VZ's 14.6.1 restore leaves Data encrypted (fs flags 0x100, keybags).

Only the guest's keystore can make an encrypted Data volume and its keys, so the restore leaves
Data out and has the first boot make it, by EACS:
- Preboot gets `/<G>/var/db/.com.apple.eacs`, an XML plist: `MigrationMode` 2 and
  `MobileObliterationOptions` {`ObliterationType` `ObliterateDataPartition`,
  `PreservedVolumeGroupUUID` G, `boot-physical-store-UUID` the main container's partition GUID,
  `DisplayProgressBar` true} (`plan::eacs_cookie`). At the boot, BaseSystem's
  `migrationModeSwitcher` commits boot mode `eacs`, and `mobile_obliterator` runs its phases,
  makes "Macintosh HD - Data", makes the keystore's D-key and M-key in the ean storage, and
  resets the VM: 84 s from the boot mode to "EACS Obliteration completed" on the M3 Max under
  HVF **[measured]**. From macOS 27 on, the request itself is `/.com.apple.eacs`, at Preboot's
  root, and the path under `/<G>/` a symbolic link to it, for the reason given below
  (`Inputs::cookie_is_linked`). On 27.3 (26C62) the Data volume it makes is unencrypted, its fs flags
  `APFS_FS_UNENCRYPTED` and its meta-crypto state the other volumes', on two restores' disks
  after their finished boots **[measured, M3 Max under HVF]**.
- EACS deletes `/<G>/LocalPolicy/*` in iSCPreboot and `boop-storage-nonces` and
  `boop-storage-misc` from NVRAM **[measured]**, and only the restore can sign the macOS
  LocalPolicy, so Ambrosia then stops ("LocalPolicy holds no single policy"). The first boot
  of 27.2.1 (26B131) under KVM left no `/<G>/` in iSCPreboot at all, and Ambrosia stopped at
  `can't read the boot objects: APFS: no "<G>" in directory 0x2`; `finish_eacs` then readied
  the VM as for the other **[measured, M1 Pro under KVM]**.
- The restore keeps the iBoot system container's partition as it wrote it (`isc.pre-eacs`,
  sparse) and the auxiliary storage (`aux.pre-eacs`). `pipeline::finish_eacs`, after that boot,
  writes the partition back and puts the two NVRAM entries back into each bank, keeping what the
  guest wrote (the ean storage's keys among it), then removes the copies. The next boot unwraps
  the D-key and unlocks Data (boot mode `_autounlock`). 27.2.1 (26B131)'s next boot went on to
  Setup Assistant **[measured, M1 Pro under KVM]**, and so did 27.3 (26C62)'s, under HVF on an
  M3 Max, once the VM had a network card **[measured]**. That boot needs one: the guest's
  time-sync clock manager takes its identity from an Ethernet interface, and without one the
  window server never starts and the boot screen's bar stays, nothing drawn on the device, so
  reims-ctl gives an arm64 VM with networking off its card on no backend
  ([docs/qemu.md](../../../docs/qemu.md), "arm64 guests: the network card") **[measured, 27.3]**.
- While the ean storage holds only `aptk`, no boot has made the keys yet. Where EACS's request
  is still on Preboot and the restore's macOS LocalPolicy in iSCPreboot (named for NVRAM's
  second policy nonce in `aux.pre-eacs`), the first boot is still to run, and `finish_eacs`
  changes nothing. Where either is gone, a first boot was cut short (a power-off or a crash
  between EACS's deletions and its reset), and no boot could ready the VM: each would stop in
  Ambrosia without the policy, or run no EACS without the request. So `finish_eacs` puts the VM
  back as the restore left it, as after a failed first boot (below), and counts the boot in
  `eacs-tries`; so it does after one that made the keys and deleted the request but left no Data
  volume of the group, and after one that left such a volume but that something other than the
  guest's own reset ended, as its caller tells it: EACS makes the volume and deletes the request
  before its template migration fills the volume, which was not done two and a half minutes later
  on 27.3.1 under TCG **[measured]**, and nothing `finish_eacs` reads on the disk tells that a boot
  was cut off meanwhile. reims-ctl goes by the reset's line in QEMU's log. What goes is only what that boot wrote: its unfinished Data volume, its
  NVRAM and ean storage writes and its logs, as the guest had not reached Setup Assistant.
- `mobile_obliterator` clears `/<G>/` in Preboot item by item, the request's `var` among them,
  and stops at the first item it can't delete. A 27.2.1 (26B131) first boot under TCG on an
  x86-64 Linux host failed to delete `PreLoginData`, which that boot had made ("Operation not
  permitted"), left `var/db/.com.apple.eacs`, `Library` and `System`, and still made Data and
  reset ("EACS completed with warnings"); the next boot ran EACS again from the request and
  deleted the LocalPolicy `finish_eacs` had put back. That second run's deletion of
  `PreLoginData` succeeded and it removed the request **[measured, 2026-12-02]**. So
  `finish_eacs` first reads Preboot for the request (`pipeline::Main`): where it is
  left, it puts the partition and the nonces back as usual but keeps the copies, counts the boot
  in `eacs-again` and asks for one more first boot, then finishes after it; after 3 boots that
  leave it, it asks for a new restore.
- What fails looks like a race in the guest: `rc.prelogindata` makes `PreLoginData` early in that
  boot, `logd` keeps its `uuidtext` there, and it was writing its first files into it in the half
  second in which `mobile_obliterator` deleted the directory, which is the first of `/<G>/` in the
  volume's order. Nothing the boot left there has a flag that forbids its deletion. After `/<G>/`
  `mobile_obliterator` goes on with the other items of Preboot's root **[measured, 27.3.1 on
  Rootstock]**. So from macOS 27 on the request lies at the root, and goes whatever becomes of
  `/<G>/`. A first boot that failed to delete `PreLoginData` removed the request, left the link to
  it, and the VM came to Setup Assistant at its next start, with no second first boot; so did one
  whose link had been made undeletable on the disk beforehand. One that could delete all of
  it left neither **[measured, 27.3.1 on Rootstock]**. The link that is left names nothing, and `finish_eacs` takes it for no request, as
  the guest does.
- Its template migration (`templateMigrator`, in the BaseSystem) depends on how the restore left
  the Update volume. With every volume recording 26A434's OS version and no
  `Update/Hardware/Battery`, 9 of 16 fresh 14.6.1 restores failed it ("MobileObliteration
  failed", `template_migration_failure_error` in NVRAM, then a recovery boot); with both as a
  restore of macOS leaves them, 6 of 6 completed **[measured, M3 Max under HVF]**. Which of the
  two it reads is not known.
- A first boot whose template migration fails writes `recovery-boot-mode` into NVRAM's `system`
  partition and restarts the VM, Data left unfinished; a first boot whose EACS completes writes
  none (`aux::recovery_boot_mode`) **[measured]**. So the restore also keeps the disk as it wrote
  it (`disk.pre-eacs`) where the file system makes a clone, which takes no space (APFS's
  `clonefile`, btrfs's and XFS's `FICLONE`, the block clone of Windows' ReFS, a Dev Drive's file
  system). Where it makes none (ext4 or NTFS, say), the restore keeps no copy and says so in its
  log. A copy wrote the disk's every byte again, 25 GiB of 27.3's, which took 73.8 s of a 283.2 s
  create on a local ext4 **[measured]**, for a rollback no recorded first boot was readied by: its
  only runs were 27.0.1's retries below, which failed again, and no first boot cut short is
  recorded. `finish_eacs` after such a boot puts the disk and the auxiliary storage back as the
  restore left them, from the disk's clone, counts the failed boot in `eacs-tries` and asks for
  one more first boot; after 20 failed boots (`EACS_MAX_TRIES`), or at once where the restore kept
  no clone, it leaves the VM as it is and asks for a new restore. Finishing removes both files.
- The template migration also fails by chance. Of 33 first boots of one restored 14.6.1 disk,
  each from a clone of it, 24 failed, in 15 to 17 s, and 9 made the Data volume, in 20 to 22 s;
  neither reims-ctl's version, QEMU's, the guest set's, the serial number nor the disk's
  `discard` decided which **[measured, M3 Max under HVF]**. At that rate the 3 tries of an
  earlier reims-ctl left 4 VMs in 10 to be restored again, and 20 leave about 1 in 500. The cause
  is a race inside the guest. `templateMigrator` looks at the new Data volume some 50 ms after its
  mount, and `fseventsd` starts on the volume at the same time. In a boot that failed,
  `fseventsd`'s first line came after the refusal, "Volume was rejected for invalid system
  contents. Failed to get contents of target disk."; in one that passed, it came before that point
  **[measured, one boot of each]**. The check refuses a volume whose root lists no entry, and the
  first entry there is the directory `fseventsd` makes **[inferred]**.
- The first boot can also stand still for good. macOS 15.6.1's `mobile_obliterator` lists the
  volumes of the iBoot system container by name, and a volume has no name in DiskArbitration until
  `diskarbitrationd` has probed it. Where one has none yet, `mobile_obliterator` crashes, before it
  erased anything, and nothing runs it again or resets the VM: the screen keeps the logo over an
  empty bar **[measured, from the memory of one such VM]**. Where QEMU emulates the CPU, 2 of 9
  first boots of one restored disk ended so, one of them 100 s after QEMU's start; the others made
  the Data volume, in 4 to 8 minutes, and so did, in 7, one of the crashed VMs started again as it
  was **[measured, TCG on an x86-64 Linux host, 4 vCPUs]**. It was not seen under HVF. So at an
  emulated first boot reims-ctl reads the kernel's console, which says that the program crashed, from a
  buffer in QEMU's memory (`first_boot.rs`), ends QEMU and starts the boot again. The disk needs
  nothing put back, and the boot counts in `eacs-tries` as a failed one does
  (`pipeline::eraser_crashed`). Where that boot had made the keystore's keys, as such a one had
  **[measured once]**, `finish_eacs` puts the iBoot system container and the nonces back and counts
  it in `eacs-tries` itself, as it does any boot that ended with the request left and no Data
  volume, one the user stopped among them.
- What makes a VM's first start succeed is those tries. reims-ctl also gives that boot, and no
  later one, the kernel argument `serial=3`, in the `BootArgs` of Ambrosia's configuration bundle
  (`FIRST_BOOT_ARGS`, crates/reims-ctl/src/prebuilt.rs), and sends its serial port nowhere
  (`-serial none`; where QEMU emulates the CPU, to the buffer above). That lowers the failures and
  does not end them. The same disk's first boots
  that made the Data volume, each from a clone of it **[all measured, M3 Max under HVF]**:

  | test | argument | serial port | made it |
  |---|---|---|---|
  | four settings in turn, 9 boots of each | none | a file | 3 of 9 |
  | the same test | `serial=3` | a file | 9 of 9 |
  | the port's target in turn, 20 boots of each | `serial=3` | a file | 19 of 20 |
  | the same test | `serial=3` | nowhere | 12 of 20 |

  Why the argument helps, and a file more, is not known. It is not a slower check alone: from the
  last NVRAM write before the check to the first after it, the boot that failed with a file took
  127 ms, and the 28 that passed with one 85 to 138 ms **[measured]**. reims-ctl uses the file, the
  VM's serial log, which keeps a kernel panic's words as well, and removes it once such a boot ended
  well.
- From QEMU's start to the reset, the first boot took 95 s on 14.6.1, 105 s on 15.6.1 and 96 s
  on 26.6.2 and 27.2.1, on the M3 Max under HVF with Ambrosia 0.1.3; each VM then went through
  Setup Assistant, its first account and two restarts, and with FileVault turned on, restarted
  by `fdesetup authrestart` with FileVault still on and its keychain item kept **[measured]**.
  27.0.1 (26A434) never completes it: its template migration failed in 5 of 5 first boots, 3 of
  them `finish_eacs`'s retries, with network access and without, from volumes laid out as
  27.2.1's are but for their release's names **[measured]**. Its cause is not known. So
  `finish_eacs`'s give-up after the last failed boot of such a build (`ALWAYS_FAILS`, read from
  `SFR/current/SystemVersion.plist` in `isc.pre-eacs`) asks for the current release, not for the
  same one restored again.

So every VM takes one boot of the guest before it is ready (`pipeline::finish_eacs` after it).
reims-ctl runs both (crates/reims-ctl/src/first_boot.rs): `reims-ctl start` of a VM holding
the copies runs `finish_eacs` before QEMU, which tells a first boot still to run from one that
ended, and its QEMU then runs that boot on QEMU's `vmapple` with Ambrosia (under HVF on a Mac,
KVM on arm64 Linux and TCG on x86-64 Linux and Windows) with `-no-reboot`, so it ends at the
guest's reset rather than in Ambrosia. The start waits on a QMP socket of its own for QEMU's
SHUTDOWN event: at the guest's reset or panic it starts the VM again, which finishes it first;
at any other end (a stop, a signal, the window closed) the wait ends, and so it does where the
command ends first, and the VM's next start finishes what that boot did. The CLI's `restore`
names that boot, and leaves it to reims-ctl.

## Upgrading a VM

An upgrade (`upgrade.rs`) is a restore into a new directory, around what a VM that has started
holds of its own. The VM is only read.

- **The Data volume** stays block for block where it is. The new disk is a clone of the old one with
  everything else punched out of it, and the main container is formed anew around the volume's
  blocks, with the old container's UUID, the volume's slot, object ID and superblock, and a
  transaction past the old one's. `apfs/src/keep.rs` finds the blocks: it walks the volume's object
  map, extent-reference tree and snapshot metadata tree, and the count its superblock keeps must
  agree.
- **Its keybag** is one more block, which holds macOS's unlock record of each user with a secure
  token. Neither the walk nor the superblock's count has it: only the container's keybag names it
  (`apfs/src/keybag.rs`). An upgrade that left its block free lost the records to a log file in
  macOS 27.3.1's first minutes **[measured]**.
- **Every used block has an owner** known here, or nothing is written: the container's own
  structures, its object map, the volumes, their superblocks and snapshots, the keybags, and the
  blocks waiting to be freed add up to what the space manager marks used.
- **Preboot's records** of the users, the login window, the network and the language are copied;
  the rest of Preboot is the new macOS's.
- **The ECID, NVRAM and the ean storage** are the VM's, but for the ean storage's `aptk`, the new
  SFR manifest. The new LocalPolicies are signed for the policy nonces NVRAM has, so the first start
  needs no change of them.

There is no EACS: the Data volume is there. In its place Preboot gets
`/<G>/var/db/.com.apple.templatemigration`, an XML plist with `MigrationMode` 0
(`plan::migration_cookie`), which asks for macOS's own migration: the first start is in the boot
mode `migration`, and BaseSystem's `migrationModeSwitcher` runs `templateMigrator`, which sets the
Data volume's content aside, copies the new macOS's `/System/Library/Templates/Data` in its place
and moves back what is the user's **[read from 27.3.1's code]**. A 26.6.2 VM's first start as 27.3.1
did all that in the one boot, about 85 s without a display, removed the request, and left
`/Library/Apple` the template's, byte for byte. Every user file outside `~/Library` was as before,
by owner, mode, size and time, and so were the users, their passwords and secure tokens, an
installed package and an app **[measured]**. Without the request `/Library/Apple`, `/private/etc`
and the rest of the old macOS's template stay, and 27.3.1 says at the login that XProtect is
damaged, as 26.6.2's is **[measured]**. SIP lets nothing in macOS write the file, so only an upgrade
from outside can.

Refused are an encrypted Data volume, one with snapshots, a disk whose
guest was not shut down (its block 0 is not the newest checkpoint), and any volume role, feature,
flag or keybag entry not known here.

## Taking over a VM of the framework's

A VM that Virtualization.framework restored, as UTM's, starts on Ambrosia from copies of its disk and
its auxiliary storage, with its ECID (`import.rs`) **[measured, 14.6.1 and 26.6.2]**. Nothing is
signed anew: its tickets are for that ECID, and its LocalPolicy is signed with a key whose chain its
kernel trusts, so it needs none of the kernel patches a restore's own keys do. `import::check` asks
for what a start needs, and changes nothing:

- the auxiliary storage has the framework's header, and the disk an iBoot system container and a main
  container;
- the main container was unmounted cleanly;
- macOS is 14 or later, has its Data volume, and FileVault is off (not tried yet);
- the kernel's display class, `IOMobileFramebufferLegacy`, has a size the guest's display driver
  knows. The size is read from the code that registers the class, so a release that Apple serves no
  IPSW of is judged too;
- the volume group has one macOS LocalPolicy, named by NVRAM's policy nonces, for the VM's ECID.

A disk in ASIF, Apple's sparse format, reads as the raw disk it holds (`asif.rs`), and reims-ctl
copies it out as one. Apple documents no such format: the module says how it was measured, and refuses
what was not.

An upgrade refuses such a VM: its container has a media keybag, which `apfs/src/keep.rs` would have to
keep, blocks and owner, and macOS 14's Data volume has flags it doesn't know.

## The ECID and the result

The tool writes into the VM's directory `disk.img`, `aux.img`, `aux.img.trimmed`, and
`machine-identifier.bin`: VZ's form, a binary plist `{ECID: n}`. The ECID is random unless one is
given. Every ticket and policy is bound to it. It also writes `isc.pre-eacs` and `aux.pre-eacs`,
and where the file system makes clones `disk.pre-eacs`, which `finish_eacs` consumes.

## Reading the IPSW

The IPSW is never unpacked to disk:
- A stored zip member is read in place, at any offset, or streamed; a deflated one is streamed.
  Every member's CRC-32 is checked as it streams ("Failure handling" has what is read in place).
- An Apple Encrypted Archive (`*.dmg.aea`, from 15.x on) is decrypted segment by segment
  (`aea.rs`), and while reads move forward, up to four threads decode the segments after theirs
  (`ahead.rs`). Its key comes from Apple's key service:
  1. The archive's auth data names `com.apple.wkms.fcs-key-url`. This is checked to be
     `https://wkms-public.apple.com/...`.
  2. That URL answers a P-256 private key in PEM.
  3. The key opens `com.apple.wkms.fcs-response`'s `wrapped-key` with HPKE base mode,
     DHKEM(P-256), HKDF-SHA256 and AES-256-GCM, with empty info and AAD. The result is the
     archive's 32-byte key (profile 1).
- A UDIF image is unpacked chunk by chunk (`udif.rs`): zero, raw, zlib, bzip2, LZFSE, LZMA and
  ADC chunks.
- A system image's APFS container is its UDIF's `Apple_APFS` partition (`image.rs`).

Each image is read where it lies, as the disk is written: nothing is unpacked to a scratch file.

**Peak scratch space:** none beyond the VM's disk and aux, and a few hundred MB of RAM for caches
(UDIF chunks, AEA segments).

## Failure handling

- The disk and aux are written under temporary names, flushed, and renamed into place only once
  every step has succeeded, the machine identifier last; a rename that fails takes back those
  made before it. An interrupted or failed restore leaves no file that looks finished.
- Before it writes, a restore needs the space it writes free where the VM goes: the system
  volume as the OS image allocates it, the images it copies whole as the IPSW stores them (the
  BaseSystem twice, the Cryptex1 images), 2 GiB for the rest (the plan's own files, 86 MB on
  14.6.1 **[measured]**; the copies kept for `finish_eacs`; APFS's metadata), and the auxiliary
  storage twice. Every file is written uncompressed, so this is more than a restore by
  Virtualization.framework takes, which compresses some (a 27.2.1 restore took 25.1 GiB from a
  23.8 GiB IPSW **[measured]**). The disk is at least 32 GiB, and at most
  2840 GiB: a larger main container has more chunk-info blocks than a space manager of one block
  lists, and the writer forms one. macOS takes the writer's containers up to that size: disks of
  128, 2048 and 2840 GiB, each with 2000 files and attached to a macOS 26.6.2 guest, passed
  `fsck_apfs` as written, and again after macOS wrote 1 GiB and 3000 files to each and deleted
  half of the 3000, and the 2000 files read back as written **[measured, TCG on an x86-64 Linux
  host]**. At 128 and 2048 GiB what macOS wrote read back the same after a remount; at 2840 GiB
  that was not run, nor was an `fsck_apfs` after the remount at any size. macOS 15.6.1 restored onto
  a disk of 2840 GiB made its Data volume in its first boot and reached Setup Assistant, and did
  again when it was started after a forced stop, with 19 GiB of the sparse disk in use **[measured
  once, HVF on an M3 Max]**.
- SIGINT or SIGTERM cancels a restore from the CLI, and the temporary files are removed. The
  restore stops between steps, and inside the containers' write, whose seal reads the whole
  system volume and whose copies write every file: the seal's read asks before each file and
  each 8 MiB of one, and each copy before each MiB, so the cancel ends the write within one of
  them. A second signal ends the process at once.
- A member that fails its CRC-32, or an archive segment that fails its HMAC or checksum, stops the
  restore with what failed. A system image that is no archive (14.x's) is read in place out of
  order, so it is read once whole for its CRC-32 before the disk is made. The CRC-32 is the
  IPSW's own, so this finds damage, not an IPSW someone altered. The manifest's digests go into
  the requests for the tickets, and no image is checked against them.
- These also stop it with clear errors: TSS refusing (build not signed), the key service
  refusing, network errors after retries, a full disk, and an IPSW without a virtual Mac identity.

## Downloading IPSWs

`reims-ctl create --ipsw latest` downloads the IPSW of the newest macOS that reims-vgpu
supports from Apple. An earlier release downloads by its version (15.6.1), by the first numbers
of one for the newest that begins with them (15), or by its build (24G90), from the tool's own
table ("The table of earlier releases"). reims-ctl's interface lists the current release, the
table's and those downloaded. Any other release is restored from an IPSW the user has.

Apple's sources, as **measured** on 2026-11-11 (macOS 27.0.1 host, 27.2.1 current):
- `https://mesu.apple.com/assets/macos/com_apple_macOSIPSW/com_apple_macOSIPSW.xml`, the
  catalog `VZMacOSRestoreImage.fetchLatestSupported` reads (its answer was this catalog's
  VirtualMac2,1 URL). It lists one release for each Mac and for the virtual Mac
  (VirtualMac2,1): the current one, 27.2.1 (26B131), with two builds for some new Macs alone
  (26B7131, 26B8132). Each release replaces the last. VirtualMac2,1's entry has the IPSW's
  version, build and URL but no digest; the physical Macs' entries for the same URL give its
  SHA-1 (`FirmwareSHA1`), which `catalog.rs` takes from them and `download.rs` checks.
- `https://gdmf.apple.com/v2/pmv` lists the versions and builds Apple offers each model,
  the virtual Mac's (`VMA2MACOSAP`) among them, with no URLs.
- Neither the iTunes version list (`s.mzstatic.com/version`) nor the software update catalogs
  list Mac IPSWs.

So no Apple catalog names the IPSWs of earlier releases, and their URLs on Apple's CDN hold a
UUID and can't be derived. The files stay there: every release for the virtual Mac from 14.0
(23A344) to 27.3.1 (26C91), 46 builds, was still on the CDN, and TSS signed the boot ticket of
each **[measured, 2026-12-22]**. TSS refused a build Apple never issued with status 94, for the
boot, SFR and Cryptex1 tickets, and signed the LocalPolicy's manifest for it, whose request
names no build **[measured]**.

### The table of earlier releases

`releases.rs` holds the earlier releases to download: each one's version, build, URL, size and
SHA-1. The owner's call (2026-12-22): what Apple still offers, the tool offers. It replaces his
call of 2026-11-11, by which only the current release was downloaded. The table is short on
purpose, since an entry is a promise that the release installs: the last release of each major
version from macOS 14 (14.6.1, 15.6.1, 26.6.2, and 27.3.1, the current one on 2026-12-22, which
Apple's catalog drops as the next one comes), and 27.2.1, the release the restore's tickets and
layout were checked against. No build of `ALWAYS_FAILS` is in it. At run time the tool talks
to Apple alone.

An entry goes in once each of these holds:
- a restore of it by this tool has reached Setup Assistant;
- the CDN answers its URL with the size in the entry, and the BuildManifest there, read by
  ranges, gives its version and build;
- TSS signs the four requests a restore makes, for a random ECID;
- the whole file's SHA-1 is the entry's.

All five entries hold these: each was restored on 2026-12-22, and its first boot made the Data
volume, was finished, and went on to Setup Assistant's first page **[measured, an arm64 Mac under
HVF with Ambrosia 0.1.4]**.

As a new release replaces the current one in Apple's catalog, the one replaced is offered no more
unless the table has it.

A release the guest's display driver shows nothing on is refused before its download, and a restore
of its IPSW before anything is written, with one to install instead (`releases::check_display`):
macOS's display class changes between releases, and the driver takes only the sizes
`guest/kext/src/RgfxLegacySwapLayout.hpp` lists. `releases::DISPLAY_CLASSES` holds the class's size
in each arm64 macOS whose IPSW Apple serves, read from its kernelcache **[measured]**, and
`releases::DRIVEN` the driver's sizes, which a test holds to that header. A release newer than the
last one read is refused too. One in neither goes on, and the user is told first that nobody tried
it.

`catalog::offered` puts the catalog's releases and the table's together, one in both once, and
`catalog::pick` chooses by name among them and the IPSWs on disk. `latest` is the newest of them
that the guest's display driver is known to show (`releases::works`), so a release Apple brings out
stops no create: until this tool knows it, `latest` goes on taking the one before, and says in one
line that a newer one is out. Asked for by its version, the newer one is refused as above. Where
Apple's catalog can't be read, `latest` is the newest IPSW on disk that works, else the table's
newest.

Before a download, `signed.rs` asks Apple whether the release can still be installed: it reads
the BuildManifest from the CDN by ranged requests and asks TSS for the boot, SFR and Cryptex1
tickets of a random ECID. A refusal of the build (status 94 or 69) ends the create before any of
the IPSW is fetched, and names the table's releases TSS does sign, which it asks for each. Every
other failure (TSS or the CDN out of reach, another status, no answer within a minute) is not a
refusal: the download goes on with a note, and the restore asks again. A restore whose tickets
TSS refuses says the same.

### The download

A download (`download.rs`) goes into `<name>.part` in its directory and only ever appends to
it: it learns the file's length first (a request for its first byte), checks the space the
rest takes, continues a part by a ranged request, and starts over by unlinking the part and
making a new one, never by truncating or rewriting a file in place. A part as long as the file
is only hashed. A file of another length than the table's is refused before any of it is
fetched. The whole file's SHA-1 is checked against the catalog's or the table's before it is
renamed to Apple's name, so the name never holds a file that isn't whole and checked; one that
doesn't match is removed. Each download holds a lock (`.<name>.lock`), so one runs at a time, looks
for the finished file again once it holds it, and removes it after the rename. A cancel (Ctrl-C
or SIGTERM, which reims-ctl's and the CLI's handlers turn into the cancel flag) ends the
download within a tenth of a second, however long a request or a body stalls, since each runs
on a thread of its own, and keeps the part and its validator for the next; before, a stop
waited for a stalled request's answer or the client's minute.

A part holds the bytes of one file. The CDN's validator of the file, its ETag (else its
Last-Modified date), is kept beside the part (`.<name>.validator`) and sent as `If-Range` with
each request that continues it, so a file that changed since is answered whole, which starts
the part over; a part whose kept validator isn't the file's now is started over before anything
is fetched, and a range that names another length than the file's ends the download, its part
removed. Before, a part went on with the new file's bytes, failed its SHA-1 at the end and was
removed, all of it, and a changed length started the part over without end.

An outage, the network down, the CDN out of reach, or the CDN answering 5xx or 429 (asking for
fewer requests), is waited out: the next try comes after a wait that doubles from 2 s to 30 s,
until bytes come again or the download is stopped. Each wait is said with what failed and how
long the outage has lasted, from the start of its first failed try, so the log of a run no one
watched reads plainly (`the download is waiting out an outage that has lasted 2 min 5 s (...):
trying again in 30 s`). What waiting doesn't end
ends the download at once: a refusal of the file (another 4xx, 403, 404 or 410 among them),
with its status, and a TLS certificate the client doesn't trust, which a host answering in the
CDN's place shows as well as a CDN whose certificate is wrong; before, a 429 ended the download
and a certificate's failure was waited out without end. A request that fails otherwise ends the
download after five tries in a row, as every failure once did.

## Network

The tool talks to Apple alone: TSS (`gs.apple.com`), the AEA key service
(`wkms-public.apple.com`), Apple's catalog of IPSWs (`mesu.apple.com`) and Apple's CDN for
IPSWs. Files come through one client (`http.rs`): HTTPS to those two hosts alone, no redirect
followed unless its target is one of them. Each request carries the User-Agent
`InetURL/1.0` (`USER_AGENT` in `lib.rs`), the one community restore tools send to these
endpoints, and nothing about the host, its user or this project.

## Dependencies

All are published crates under licenses the repository accepts (GPL-2.0-or-later OR
LGPL-3.0-or-later):
- `aea-tools` (MIT OR Apache-2.0), AEA decryption. Its segment index is replaced here: its
  stream counts clusters from the compressed size and panics past it;
- `hpke` (MIT/Apache-2.0) and `p256` (Apache-2.0 OR MIT), the archive key;
- `zip` (MIT), the IPSW's directory;
- `flate2`, `bzip2`, `lzfse_rust` (MIT OR Apache-2.0) and `lzma-rs` (MIT), decompression.
  `bzip2` decodes with `libbz2-rs-sys`, under bzip2's own license (`bzip2-1.0.6`, BSD-style), as
  the C libbzip2 is;
- `plist` (MIT), `serde_json` and `base64` (MIT OR Apache-2.0);
- `ureq` (MIT OR Apache-2.0) with rustls, HTTPS. Its default roots come from `webpki-roots`
  (CDLA-Permissive-2.0, Mozilla's root store as data); TSS is verified against Apple Root CA
  alone (`tss.rs`);
- `sha2`, `crc32fast`, `getrandom`, `libc`, `uuid`, `anyhow`, `clap` (MIT OR Apache-2.0);
- `p384` (Apache-2.0 OR MIT), the LocalPolicies' signatures;
- `reims-apfs` (`apfs/`, written here), the APFS containers.

Written here:
- Image4 (`img4.rs`): parsing, stitching and checking tickets against components;
- the UDIF reader. The published crates read whole partitions, not random offsets, which the
  system image needs to be read where it lies;
- the GPT, NVRAM and LocalPolicy writers.
