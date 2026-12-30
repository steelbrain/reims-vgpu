//! The rt platform's copies of host pages, the floor of an import of them (`super::buffer`'s
//! docs, "A copy at the refusal point"): pages that rt imports neither by their pointer nor as a
//! dma-buf of their files, and pages whose GPU writes are dropped, are imported as a copy
//! ([`import`]), a Shared block of rt's own that holds their bytes.
//!
//! - **The copy.** A Shared block rt takes for it (rt's `take_block`), the pages' bytes at its
//!   start and zeros past them to the block's end. A texture over a buffer in it lies in place
//!   where the device's linear image takes the texture, as over any Shared buffer of rt's, not in
//!   an image of its own that rt copies the buffer's bytes into at each submission that uses it,
//!   as over an import (rt's `Buffer::new_texture`). The device answers the pages, not the copy,
//!   as a buffer's `contents` and as the block's mapping (`super::buffer::KnownBlocks`).
//! - **The base.** For each copy of pages whose GPU writes reach them, the bytes the pages and
//!   the copy last agreed on, in the process's memory, for the 4 KiB chunks a use that can write
//!   the copy has reached. Its memory, a word per 8 bytes of the pages and a mark a chunk, is
//!   taken whole at the first commit whose use can write the copy, so a copy that is only read
//!   takes none, which on Windows would count against the commit limit. It is taken before rt is
//!   handed the command buffer: where the process has none left, the commit is refused, counted
//!   ([`NO_BASE_CODE`]), and the command buffer ends with Metal's error of no memory, since the
//!   bytes its work wrote could be told from the CPU's no more, and would be lost; so is a
//!   `replaceRegion:` over the copy. A chunk takes its base at the first commit whose use can
//!   write it, the pages' bytes that commit's compare read and wrote into the copy ("Copied in"),
//!   never the pages read again, which the guest may have written since, and keeps it until the
//!   copy goes. A chunk no such use has reached has none and needs none: no
//!   GPU work wrote it, so the copy holds the bytes the two sides last agreed on, and a sync
//!   compares the pages with the copy there ([`BASE_MOST_KIB_CODE`] counts the chunks given
//!   theirs). A copy of pages whose GPU writes are dropped has none.
//! - **Synced for the command buffers that use it** ([`Used`]), as Metal makes resident for a
//!   command buffer the resources its encoders set and those it declares, and no others: a
//!   buffer, a texture or a heap over the copy that an encoder sets (a buffer or texture bound, a
//!   blit's source or destination, an attachment of its pass, an index or tessellation factor
//!   buffer), or that it declares with `useResource:` or `useHeap:`, which Metal asks for a
//!   resource a shader reaches through an address (an argument buffer's). Each object over a copy
//!   holds it from its make, so a use costs one check; a command buffer that uses no copy syncs
//!   none. A render encoder notes a bound buffer for reading, then for writing where a draw's
//!   pipeline can write its slot, all bound slots for indirect command buffers. A compute encoder
//!   notes every bound buffer for writing. A blit's destination or fill, an attachment, a
//!   visibility result buffer, a heap, a texture of shader-write or atomic usage bound to a
//!   shader's slot (except a YCbCr texture held as its planes, `RtTexture::shader_writes`) and
//!   a resource declared for writing can write the copy. An index, indirect or tessellation
//!   factor buffer, a blit's source, another texture bound to a
//!   shader's slot and a resource declared for reading alone cannot.
//! - **By the bytes each use reaches** ([`Used::buffer_ranges`], [`Used::texture`]): each use of
//!   a buffer over the copy (the copy's own, a heap's in it, one pinned in it) notes the bytes it
//!   reaches from the buffer's offset in the copy's block, the copy's first byte being the
//!   block's. A blit's copy between buffers and a fill of a buffer note the bytes they read or
//!   write. A copy between a buffer and a texture whose rows and images of the texture's format
//!   say where its bytes lie (`super::blit`'s `buffer_image_ranges`) notes each row from its
//!   first byte to its last texel's end; where the padding after each row is under a chunk
//!   (`CHUNK`, 4 KiB), its rows are noted as one span, padding included, and likewise its images
//!   where the gap after each is under a chunk, as such a gap cannot hold a whole chunk that no
//!   row reaches. A buffer bound to
//!   a shader's slot, an index, indirect, tessellation factor or visibility result buffer, a
//!   synchronize of a buffer, a copy between a buffer and a texture of a combined depth and
//!   stencil format with no option, which names neither aspect's bytes, and a buffer declared
//!   with `useResource:` note every byte of the buffer. A texture over a buffer (bound, declared,
//!   an attachment, a blit's or a synchronize's), or a view of one, notes the bytes of the buffer
//!   it lies over (`RtTexture::over`), and every byte of the buffer where it is rt's texture over
//!   both planes of a surface (`RtTexture::is_two_plane`), whose bytes it names plane 0's of, or
//!   where it lies over none of them. A blit's copy out of a part of a texture that lies in a
//!   copy whose GPU writes are dropped, its image in place, notes the part's rows alone
//!   (`super::blit`'s `note_blit_rows`). A use of a Managed buffer with a device copy, or of a
//!   texture over one, notes the ranges named to it and not yet taken alone, but a synchronize
//!   ("Named to a device copy"). Metal asks no more: a command buffer's work reaches the
//!   resources its encoders set and those they declare, `useResource:` for a resource reached
//!   through an address ("must be called before encoding any dispatch commands which may access
//!   the resource through an argument buffer", the macOS 27.2 SDK's
//!   `MTLComputeCommandEncoder.h`), `useHeap:` for a heap's resources and a residency set for
//!   its members; a shader reaches another resource's bytes only through that resource's
//!   address, which makes the copy escaped (below), and no header names a byte past a buffer's
//!   length as the buffer's. Ranges join where their 4 KiB chunks overlap or touch, keeping up
//!   to [`MAX_RANGES`] runs each for reads and writes. A read of a copy whose writes are
//!   dropped can also keep a longer series of equally spaced rows ([`ReadRows`]). A sync
//!   visits those chunks alone ("Compared a chunk at a time"). Every other use syncs the whole of
//!   the copy: a heap over the copy, whose resources its work may reach through their addresses; a
//!   texture over a heap in it, or over a buffer that went; a range apart from [`MAX_RANGES`]
//!   others with which it forms no such series; and an escaped copy (below). A copy of pages whose GPU writes are dropped is written whole,
//!   whatever its uses reach, at a commit whose uses can write it as rt finds ("Refined by what
//!   rt's recorded commands actually write"), at each sync while such a command buffer is in
//!   flight and at the first after ("Writes dropped"), and one of unchanging pages whole again
//!   at each completion ("Unchanging pages").
//! - **For a tiled texture, at its takes alone** ([`TiledOver`]): a tiled texture
//!   (`super::buffer`'s docs, "Tiled textures") is an image of its own that takes the bytes it
//!   lies over at its first use and again at the first after a `didModifyData`, and reads them at
//!   no other. So a use of one that cannot write it notes the texture, and the commit syncs its
//!   bytes only where it still owes a take as the command buffer commits: a command buffer never
//!   committed takes nothing, and the next that uses the texture syncs them. The guest's
//!   WindowServer draws the pictures of the apps' layers through such textures over read-only
//!   pages: each frame wrote every picture it drew into its copy again, 200 GB in four minutes of
//!   moving layers for the 161 MB the textures took (a macOS 26.7.2 guest, 2026-12-24).
//! - **Written on the CPU through rt** ([`before_cpu_write`]): `replaceRegion:` of a texture over
//!   a copy puts its bytes in the copy, not the pages, outside any command buffer. The chunks the
//!   texture lies over are synced first as a commit's use that can write them syncs them, so each
//!   has its base, and the bytes written stay in the copy until a completion whose work can write
//!   them writes them into the pages.
//! - **Named to a device copy** ([`Pending`], [`modified`], [`made`]): a Managed buffer over a
//!   copy, on a GPU with memory of its own, has a device copy of rt's, which the GPU's work reads
//!   and writes in place of the copy: rt touches the copy for it only to fill the device copy from
//!   it and, at a synchronize, to copy the device copy into it (rt's `Buffer::shared_range`). rt
//!   fills the device copy at two points alone:
//!   - its first bytes, at the next commit of any command buffer after its make (rt's
//!     `Device::new_managed_buffer`). A copy made for the buffer holds the pages' bytes as it is
//!     made; over a copy made before it, which may hold older bytes there, they are copied in
//!     from the pages at the make, before rt hears of the buffer ([`made`]);
//!   - the ranges `didModifyRange:` named, at the first commit, on any queue, of a command buffer
//!     whose encoders name the buffer, with the bytes the copy holds as rt's copy runs (rt's
//!     `Buffer::did_modify_range`), a range here being the bytes rt may read for the name: the
//!     whole of a short buffer whose device copy the GPU wrote nothing of (rt's
//!     `Buffer::modified_range`). Each range is copied in as it is named, before rt hears of it
//!     ([`modified`]), and kept on the buffer, pending ([`Pending`]), until a commit whose
//!     command buffer uses the buffer takes it into the bytes that use reads ([`take_named`]).
//!     An encoder names the buffer in rt by binding it to a slot of any stage, declaring it with
//!     `useResource:`, a blit's copy from or into it, a fill of it, a copy between it and a
//!     texture, a synchronize of it, taking it as an index, indirect (an execution's range among
//!     them), tessellation factor or visibility result buffer or as a patch draw's index buffer,
//!     or through a texture over it; each is a use here ([`Used`]), so the ranges are synced at
//!     exactly the commits where rt reads them, and a write after the name and before that
//!     commit reaches the device copy, as rt's copy reads it.
//!
//!   So a use of such a buffer, or of a texture over it, reads the ranges pending alone, none
//!   where none is, and notes no write: its work writes the device copy. A synchronize of it,
//!   rt's copy of the device copy into the copy, is a use that writes every byte of the buffer,
//!   or of the texture's span, and takes the ranges pending too. The ranges are the buffer's own
//!   and go with it: a buffer made again over the same bytes holds none. A command rt refuses,
//!   counted as refused, names nothing in rt while its use is noted here, so a commit that names
//!   the buffer only there takes its ranges one commit early; a commit rt refuses names them
//!   again, for the next ([`Taken::give_back`]).
//! - **And for every command buffer of its process once it escaped** ([`Used::escaped`]): a copy
//!   under an object whose identity left the guest's Metal with no message naming it (core's
//!   `EscapedCopies`: a buffer's `gpuAddress` read, written by an argument encoder, under a
//!   texture whose `gpuResourceID` was read, or added to a residency set; a heap from its make)
//!   may be reached through memory with no use naming it, so each commit of its process's command
//!   buffers whose commands may reach memory outside their bound slots (`rt::CommandBuffer::
//!   reads_unbound` or `writes_unbound`) syncs it, from the escape until the last such object
//!   goes: read-only when only `reads_unbound` holds, and as a use that can write it when
//!   `writes_unbound` holds. A commit whose commands reach their bound slots alone (blits, and
//!   dispatches and draws whose functions reach nothing through an argument buffer, an address,
//!   a resource ID or an indirect command buffer) cannot reach an escaped copy through an unbound
//!   address and skips it. A copy no object of which escaped is reached through no address the
//!   guest holds.
//! - **Declared to rt at the commits that sync it once it escaped** ([`declare`], from
//!   `super::command`'s commit, before rt is handed the command buffer): rt flushes and
//!   invalidates only the Shared memory a command buffer's bindings and declarations name (rt's
//!   README, "Shared memory's coherence"), and no binding or declaration of the guest's names an
//!   escaped copy. So each commit that syncs escaped copies declares each one's block to rt: when
//!   `writes_unbound` holds, through rt's `use_heap` in a serial compute encoder with no dispatch
//!   (which records nothing and moves no heap texture, rt keeping the block as reached and
//!   written until the command buffer retires); when only `reads_unbound` holds, through rt's
//!   `declare_read_block` directly on the command buffer (flushed before submission on
//!   non-coherent Shared memory, with no completion flush or invalidate). One declaration a copy a
//!   commit that reaches unbound memory, on every device.
//!   - A declaration costs its block, not its copy. A copy's block is its own, the copy's length
//!     rounded up to 64 KiB (rt's `take_block`; to the device's `bufferImageGranularity` where
//!     that is larger). Where the device's Shared memory type is not host-coherent, `use_heap`
//!     flushes the kept block whole before the submission and again before the completion, and
//!     invalidates it whole before the completion: an 8 KiB copy, two 4 KiB pages, costs each
//!     commit that declares it as a write two flushes and one invalidate of 64 KiB, each 8 times
//!     its bytes (measured with `use_heap` at every declaration, on an Iris Xe whose cached types
//!     rt was made to read as not coherent: two such copies, 262144 bytes flushed in 2 calls and
//!     131072 invalidated in 1). `declare_read_block` flushes the block whole once, before the
//!     submission, and flushes and invalidates none of it at the completion (rt's
//!     `CommandBuffer::declare_read_block`): one flush of 64 KiB for the 8 KiB copy, read from
//!     rt's docs, not measured. Where the type is host-coherent, rt makes no call.
//!   - A residency set's members are declared only as a commit syncs them. The guest's set never
//!     reaches the host: a buffer's joining one, or a texture's over it, is noted as its escape
//!     where it is the first, and the decoder lists the copy under the buffer where it lies over
//!     one (`Buffer::escaped_copy`) and nothing where it does not. So a member over no copy is
//!     declared at no commit, and a member's copy at each commit that syncs it, as any escaped
//!     copy.
//! - **Refined by what rt's recorded commands actually write** ([`refine_writes`]): even a buffer
//!   bound to a writable slot may see no work. Before `copy_in` and completion scheduling,
//!   when `!rt.writes_unbound()`, each copy whose block `rt.wrote_block` proves no recorded
//!   command wrote is demoted to read-only while keeping its recorded write ranges intact for
//!   `copy_in`, without expanding `reads` past [`MAX_RANGES`]. A demoted copy whose GPU writes
//!   reach the pages is not merged back at the completion; one whose GPU writes are dropped is
//!   written from the pages at the commit as for a use that only reads it, and the commit marks
//!   it neither as written since its last whole write nor as written by a command buffer in
//!   flight, the marks that make later commits write it whole ("Writes dropped").
//! - **Copied in at the commits that use it** ([`copy_in`], from `super::command`'s commit,
//!   before rt is handed the command buffer, so before the work that reads it): every byte of the
//!   pages in a chunk the work can read or write that differs from the base is written into the
//!   copy and the base, the copy standing for a chunk's base where it has none ("The base"). A
//!   byte the CPU did not change is never written, so a GPU write to the copy by work still in
//!   flight, which has a base, stays. Where
//!   the device's Shared memory type is host-coherent, the GPU reads the bytes written with no
//!   flush; where it is not, rt flushes the Shared memory the command buffer keeps before it
//!   submits it, and flushes then invalidates what it may write before its completed handlers run
//!   (rt's README, "Shared memory's coherence"), which covers a copy the command buffer binds or
//!   declares, an escaped copy among them ("Declared to rt"). A copy of pages whose GPU writes
//!   are dropped has no base: the chunks its uses reach are written from the pages as they are
//!   instead, or the whole of it ("Writes dropped").
//! - **Merged back at the completions of the command buffers that can write it** ([`merging`],
//!   the first of the command buffer's completed handlers, so before core's and before a waiter
//!   returns): every byte of the copy in a chunk the work can write that differs from the base
//!   is written into the pages where the pages' byte still is the base's, and the base takes the
//!   copy's byte. A byte both sides changed keeps the CPU's, which the next commit that uses it
//!   copies in, as Metal keeps the
//!   later of two writes. A byte the guest writes between the merge's read of it and its store is
//!   lost only where the GPU changed it too. A command buffer whose uses of a copy can only read
//!   it neither merges it back nor puts back its bytes: its work wrote none of them.
//! - **Not after a reset** ([`merging`]): a command buffer made before a begin or an end of its
//!   device's reset (`RtDevice::reset_begins`, `reset_ends`; for a part, the command buffer it was
//!   cut from) whose completion comes after it writes nothing of the GPU's back into the pages:
//!   they are the rebooted guest's, as a GPU's reset stops its DMA into them. Each copy whose
//!   write-back it leaves is counted ([`SKIPPED_AT_RESET_CODE`]), the process's first with a line.
//!   The GPU's bytes stay in the copy, where no object of the rebooted guest's reaches them: the
//!   device's reset drops every object over the guest's pages, and a block made after it is a
//!   copy of its own. A copy of unchanging pages is still written again from them.
//! - **Compared a chunk at a time** (`CHUNK`, 4 KiB): at a commit, a chunk of the pages is copied
//!   out with a raw copy, as memory the guest writes at any time is read, and compared with the
//!   base's (the copy's where the chunk has no base, "The base"); at a completion, a chunk of the
//!   copy is compared with the base's in place. Each is compared 64 bytes at a time
//!   (`first_diff_block`), and only a block that differs a word and then a byte at a time; at a
//!   completion each word of such a block is read again, as work still in flight may write the copy
//!   meanwhile (`Copied::merge_back`). A word of which not all bytes change is stored byte by byte
//!   where the other side may have written the rest, into the pages and into a chunk of the copy
//!   that has a base, and whole into a chunk of the copy with none.
//! - **Writes dropped** where the copy is of pages whose GPU writes Metal drops ([`Kind::Drops`]:
//!   pages their process maps read-only, `super::buffer`'s docs, "Read-only memory"): nothing is
//!   ever written into the pages, and the copy has no base. A commit whose uses can write the copy
//!   writes the whole of the pages into it, and so does each sync of it while a command buffer with
//!   such a use is in flight, from that command buffer's commit to its completion, and the first
//!   sync after the last of them completed. Any other sync writes each chunk its uses reach from
//!   the pages as they are, with no compare; a chunk it does not reach keeps what an earlier sync
//!   wrote until a commit that reaches it. So the CPU and the command buffers committed after a
//!   write read the pages' bytes, as the M3 Max, the 5300M and the UHD 630 answer
//!   (docs/graphics-kext/dgpu-oracle.md, Q38). A completion writes nothing of such a copy. Within a
//!   command buffer, and between command buffers in flight at once, a read after the GPU's write
//!   sees the write until the next commit that uses the copy, which writes over it, that of work
//!   still in flight among it.
//! - **Unchanging pages** ([`Kind::Unchanging`]): a copy of pages whose GPU writes are dropped
//!   that no one writes while the block lives, a file's own on a volume mounted read-only,
//!   anonymous memory with a copy pending, or anonymous memory its process's mapping alone holds
//!   (`RGFX_SURFACE_PAGES_UNCHANGING`, the guest's word, read once as the copy is made).
//!   Such a copy has no base and is never copied in: its bytes are the pages' as it was made. At
//!   each completion of a command buffer that can write it, the whole of the copy is written
//!   again from the pages, which drops the GPU's writes as above. Where the guest's word was
//!   false (a process that wrote the pages after all), the GPU reads the bytes the pages held as
//!   the copy was made, or at the last such completion, until the next one: documented Metal says
//!   nothing of a GPU's reads of memory a process writes after it said it would not.
//! - **Released** as the last of its holders lets go of it: the objects over it, the command
//!   buffers that used it, until their completed handlers ran, the device's known blocks while
//!   its block is known, and its process's escaped copies. Then its import's release runs (the
//!   buffer's deallocator among it), with no sync in progress, and its block goes back to rt,
//!   which frees it once no buffer of rt's over it and no command buffer that used it remains. A
//!   copy just made is held by [`import`] too, until the make that asked for it holds it
//!   ([`Fresh`]).
//!
//! Counted: the bytes the CPU changed that commits wrote into copies ([`IN_BYTES_CODE`]) and the
//! GPU's that completions wrote into pages ([`BACK_BYTES_CODE`]), the render passes that store
//! into a copy whose writes are dropped ([`STORE_OUTS_CODE`]), and the nanoseconds the syncs took
//! ([`SYNC_NS_CODE`]); by kind ([`COMMITS_CODES`], [`BYTES_CODES`], [`NS_CODES`]), the commits that
//! use a copy, the bytes the syncs went through (the writable copies' compared, the read-only
//! ones' written, the unchanging ones' written again), and their nanoseconds, of which the
//! writable copies' completions' part ([`MERGE_NS_CODE`]); the copies out of textures over a
//! read-only copy that sync their rows alone ([`TEXTURE_ROWS_CODE`]), and the bytes that a long
//! series of rows left unsynced ([`ROWS_SAVED_BYTES_CODE`]); the most KiB the live copies' blocks
//! and their bases held at once ([`LIVE_MOST_KIB_CODE`], [`BASE_MOST_KIB_CODE`]); as each copy of
//! pages whose writes are dropped is made, it and its KiB, by whether the pages are unchanging and
//! how their process maps them ([`MADE_READ_ONLY_CODE`], [`UNCHANGING_KIB_CODE`],
//! [`UNCHANGING_COW_KIB_CODE`], [`READ_ONLY_KIB_CODE`]); and the escaped copies the commits
//! declared to rt ([`DECLARATIONS_CODE`]), with the commits that declared one
//! ([`DECLARING_COMMITS_CODE`]).

use std::collections::BTreeMap;
use std::iter::Peekable;
use std::ops::Range;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Weak};

use metal2vulkan_runtime as rt;

use crate::answer::Counter;
use crate::core::num::{ToU64 as _, ToUsize as _};
use crate::core::platform::blit::ResourceRef;
use crate::core::platform::device::NoCopyDeallocator;
use crate::core::platform::made_again::ImportCapture;
use crate::core::platform::os::Clock as _;
use crate::core::platform::os::clock::MonoTime;
use crate::core::platform::values::PagesAccess;
use crate::core::sync::Mutex;
use crate::{counted, first_time};

use super::RtPlatform;
use super::buffer::RtBuffer;
use super::heap::RtHeap;
use super::tiled::Tiled;

/// The code whose count is the bytes the CPU changed in copied pages whose GPU writes reach them
/// that commits wrote into their copies ([`copy_in`]).
pub const IN_BYTES_CODE: &str = "rt-copied-in-bytes";

/// The code whose count is the bytes the GPU changed in copies that completions wrote into their
/// pages ([`merging`]).
pub const BACK_BYTES_CODE: &str = "rt-copied-back-bytes";

/// The code whose count is the commits and the `replaceRegion:`s refused as the process had no
/// memory for the base of a copy they write (the module's docs, "The base").
pub const NO_BASE_CODE: &str = "rt-copied-no-base";

/// The code whose count is the copies whose GPU writes a completion did not write back into their
/// pages, its command buffer made before a reset of the device that came before it ([`merging`];
/// the module's docs, "Not after a reset").
pub const SKIPPED_AT_RESET_CODE: &str = "rt-copied-merges-skipped-at-reset";

/// The code whose count is the bytes of unchanging pages that completions wrote into their copies
/// again, putting back the GPU's writes ([`merging`], the module's docs, "Unchanging pages").
pub const RESTORED_BYTES_CODE: &str = "rt-copied-restored-bytes";

/// The codes whose counts are the commits that use a copy, by kind ([`kind_at`]): of pages whose
/// GPU writes reach them, which the commit compares; of read-only pages that may change, which it
/// writes, the chunks its uses reach or the whole ("Writes dropped"); of unchanging pages, which
/// it leaves as they are ([`copy_in`]).
pub const COMMITS_CODES: [&str; KINDS] = [
    "rt-copied-writable-commits",
    "rt-copied-read-only-commits",
    "rt-copied-unchanging-commits",
];

/// The codes whose counts are the bytes the syncs went through, by kind ([`kind_at`]): those of
/// the copies of pages whose GPU writes reach them that the commits and completions compared,
/// those of the read-only copies the commits wrote, and those of unchanging pages the
/// completions wrote again ([`RESTORED_BYTES_CODE`]).
pub const BYTES_CODES: [&str; KINDS] = [
    "rt-copied-writable-compared-bytes",
    "rt-copied-read-only-copied-bytes",
    RESTORED_BYTES_CODE,
];

/// The codes whose counts are the nanoseconds the syncs took, by kind ([`kind_at`],
/// [`BYTES_CODES`]).
pub const NS_CODES: [&str; KINDS] = [
    "rt-copied-writable-sync-ns",
    "rt-copied-read-only-sync-ns",
    "rt-copied-unchanging-sync-ns",
];

/// The code whose count is the copies out of a part of a texture over a read-only copy whose rows
/// alone the commit syncs, as the texture lies in the copy in place (`super::blit`'s
/// `note_blit_rows`; the module's docs, "Synced for the command buffers that use it").
pub const TEXTURE_ROWS_CODE: &str = "rt-copied-read-only-texture-regions";

/// The code whose count is the bytes of read-only copies that the commits left as they were, their
/// uses reading a longer series of rows than [`MAX_RANGES`] ([`ReadRows`]): the copy's length less
/// what the sync wrote, once a sync.
pub const ROWS_SAVED_BYTES_CODE: &str = "rt-copied-read-only-row-saved-bytes";

/// The code whose count is the uses of a tiled texture over a copy that synced none of its bytes,
/// as the texture owed no take ([`TiledOver`]), each once a command buffer.
pub const TILED_KEPT_CODE: &str = "rt-copied-tiled-uses-kept";

/// The kinds of copies ([`Kind`], [`kind_at`]).
const KINDS: usize = 3;

/// The code whose count is the KiB of the copies made of unchanging pages whose process maps them
/// with no write in their maximum protection ([`import`], [`Kind::Unchanging`]).
pub const UNCHANGING_KIB_CODE: &str = "rt-copied-unchanging-kib";

/// The code whose count is the KiB of the copies made of unchanging pages whose process maps them
/// private and copy-on-write ([`import`], [`Kind::Unchanging`]'s `copy_on_write`).
pub const UNCHANGING_COW_KIB_CODE: &str = "rt-copied-unchanging-cow-kib";

/// The code whose count is the KiB of the copies made of pages whose GPU writes are dropped and
/// which may change ([`import`], [`Kind::Drops`]).
pub const READ_ONLY_KIB_CODE: &str = "rt-copied-read-only-kib";

/// The codes whose counts are the copies made of pages whose GPU writes are dropped, by what their
/// KiB are counted by: of pages that may change ([`READ_ONLY_KIB_CODE`]), of unchanging pages
/// with no write in their maximum protection ([`UNCHANGING_KIB_CODE`]), and of unchanging pages
/// mapped private and copy-on-write ([`UNCHANGING_COW_KIB_CODE`]). Each such copy counts under
/// one of the three, once, and they sum to `super::buffer`'s
/// [`IMPORTS_READ_ONLY`](super::buffer::IMPORTS_READ_ONLY).
pub const MADE_READ_ONLY_CODE: &str = "rt-imports-read-only-mutable";
/// See [`MADE_READ_ONLY_CODE`].
pub const MADE_UNCHANGING_CODE: &str = "rt-imports-read-only-unchanging";
/// See [`MADE_READ_ONLY_CODE`].
pub const MADE_UNCHANGING_COW_CODE: &str = "rt-imports-read-only-unchanging-cow";

/// The code whose count is the render passes with an attachment over a copy whose writes are
/// dropped ([`store_outs`]): the 5300M and the UHD 630 complete such a pass, its store dropped
/// with the copy's other writes, as rt's does; the M3 Max faults it
/// (docs/graphics-kext/dgpu-oracle.md, Q38).
pub const STORE_OUTS_CODE: &str = "rt-copied-store-outs";

/// The code whose count is the nanoseconds the copies' syncs took, on the committing thread and
/// on the thread that runs the command buffers' completed handlers.
pub const SYNC_NS_CODE: &str = "rt-copied-sync-cpu-ns";

/// The code whose count is the most KiB of copies live at once, each its block's bytes, the host
/// memory the copies hold ([`import`]; no degradation): raised as the live copies pass it.
pub const LIVE_MOST_KIB_CODE: &str = "rt-copied-live-most-kib";

/// The code whose count is the most KiB of the live copies' bases at once, the chunks given theirs
/// ("The base"; no degradation): raised as the chunks given theirs at the commits pass it.
pub const BASE_MOST_KIB_CODE: &str = "rt-copied-base-most-kib";

/// The code whose count is the nanoseconds the completions' syncs of copies of pages whose GPU
/// writes reach them took ([`merge_back`]; no degradation): of [`NS_CODES`]' first count, the part
/// on the thread that runs the command buffers' completed handlers, the rest the commits'.
pub const MERGE_NS_CODE: &str = "rt-copied-writable-merge-ns";

/// The code whose count is the escaped copies the commits declared to rt ([`declare`]): one a
/// copy a commit that syncs it, declared as a read (rt's `declare_read_block`) or as a write
/// (rt's `use_heap`), the two counted together.
pub const DECLARATIONS_CODE: &str = "rt-copied-escaped-declarations";

/// The code whose count is the commits that declared an escaped copy to rt ([`declare`]), which
/// [`DECLARATIONS_CODE`]'s count is a sum over.
pub const DECLARING_COMMITS_CODE: &str = "rt-copied-escaped-declaring-commits";

/// The counters of the codes the commits and the completions count at each sync, with no lock
/// (`crate::answer::Counter`): [`COMMITS_CODES`], [`BYTES_CODES`], [`NS_CODES`],
/// [`IN_BYTES_CODE`], [`BACK_BYTES_CODE`], [`SYNC_NS_CODE`], [`MERGE_NS_CODE`],
/// [`DECLARATIONS_CODE`] and [`DECLARING_COMMITS_CODE`].
static COMMITS: [Counter; KINDS] = Counter::each(COMMITS_CODES);
static BYTES: [Counter; KINDS] = Counter::each(BYTES_CODES);
static NS: [Counter; KINDS] = Counter::each(NS_CODES);
static IN_BYTES: Counter = Counter::new(IN_BYTES_CODE);
static BACK_BYTES: Counter = Counter::new(BACK_BYTES_CODE);
static SYNC_NS: Counter = Counter::new(SYNC_NS_CODE);
static MERGE_NS: Counter = Counter::new(MERGE_NS_CODE);
static DECLARATIONS: Counter = Counter::new(DECLARATIONS_CODE);
static DECLARING_COMMITS: Counter = Counter::new(DECLARING_COMMITS_CODE);

/// The bytes a sync compares at a time.
pub(super) const CHUNK: usize = 4096;

/// A chunk's 8-byte words.
const WORDS: usize = CHUNK / 8;

/// The bytes of a chunk compared with no branch between them ([`first_diff_block`]).
const BLOCK: usize = 64;

/// `MTLResourceUsageRead`.
const USAGE_READ: u64 = 1;

/// `MTLResourceUsageSample`.
const USAGE_SAMPLE: u64 = 4;

/// The live copies, by their blocks (the module's docs, "Released").
static COPIES: Mutex<BTreeMap<rt::BlockId, Entry>> = Mutex::new(BTreeMap::new());

/// How many copies are live: none, and a commit or a buffer's `contents` asks nothing more.
static LIVE: AtomicUsize = AtomicUsize::new(0);

/// The bytes of the live copies' blocks, and the most KiB they came to, which
/// [`LIVE_MOST_KIB_CODE`]'s count rises to.
static LIVE_BYTES: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

/// The bytes of the live copies' bases, and the most KiB they came to, which
/// [`BASE_MOST_KIB_CODE`]'s count rises to.
static BASE_BYTES: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

/// A copy of a block of `bytes` came live ([`import`]): [`LIVE_MOST_KIB_CODE`]'s count raised to
/// the live copies' KiB where they pass it.
fn live_bytes_rose(bytes: u64) {
    gauge_rose(&LIVE_BYTES, LIVE_MOST_KIB_CODE, bytes);
}

/// `bytes` more of what `gauge` holds, its bytes live and the most KiB they came to, came live:
/// `code`'s count raised to the live KiB where they pass the most.
fn gauge_rose(gauge: &[AtomicU64; 2], code: &'static str, bytes: u64) {
    let [live, most] = gauge;
    let now = live
        .fetch_add(bytes, Ordering::AcqRel)
        .saturating_add(bytes);
    let kib = now.div_ceil(1024);
    let was = most.fetch_max(kib, Ordering::AcqRel);
    if kib > was {
        crate::answer::count_measure_by(code, kib - was);
    }
}

/// A live copy as [`COPIES`] keeps it: as its holders hold it, and a copy just made held here too
/// until the make that asked for it holds it ([`Fresh`]). No copy is dropped while [`COPIES`] is
/// locked, since its drop locks it.
struct Entry {
    /// The copy, while a holder holds it.
    copy: Weak<Copied>,
    /// The copy, until the make that asked for it holds it.
    fresh: Option<Arc<Copied>>,
}

/// What a copy does with the GPU's writes to it and with the CPU's to its pages (the module's
/// docs).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Kind {
    /// The CPU's writes are copied in at the commits, and the GPU's merged back at the
    /// completions ("Copied in", "Merged back").
    Merges,
    /// The pages are written into the copy at the commits that use it, whole after a use that can
    /// write it, which drops the GPU's writes ("Writes dropped").
    Drops,
    /// The pages never change, and the GPU's writes are dropped at the completions ("Unchanging
    /// pages"); `copy_on_write` where their process maps them private and copy-on-write.
    Unchanging {
        /// The process maps the pages private and copy-on-write.
        copy_on_write: bool,
    },
}

impl Kind {
    /// The kind of a copy of pages their process maps as `access`.
    pub(super) fn of(access: PagesAccess) -> Kind {
        match access {
            PagesAccess::Writable => Kind::Merges,
            PagesAccess::ReadOnly => Kind::Drops,
            PagesAccess::Unchanging { copy_on_write } => Kind::Unchanging { copy_on_write },
        }
    }

    /// Whether the GPU's writes to the copy are dropped.
    pub(super) fn drops(self) -> bool {
        self != Kind::Merges
    }
}

/// The place of `kind`'s counts in the codes' arrays ([`COMMITS_CODES`]).
fn kind_at(kind: Kind) -> usize {
    match kind {
        Kind::Merges => 0,
        Kind::Drops => 1,
        Kind::Unchanging { .. } => 2,
    }
}

/// What the syncs of a commit or of a completion did, counted as they end ([`Tally::count`]).
#[derive(Default)]
struct Tally {
    /// The bytes written: the CPU's into copies at a commit ([`IN_BYTES_CODE`]), the GPU's into
    /// pages at a completion ([`BACK_BYTES_CODE`]), of the copies whose GPU writes reach them.
    written: u64,
    /// By kind ([`kind_at`]): whether a copy of it was synced, the bytes the syncs went through,
    /// and their nanoseconds.
    kinds: [(bool, u64, u64); KINDS],
}

impl Tally {
    /// Notes a sync of `copied` that wrote `written` bytes, went through `bytes` and took the time
    /// since `began` on `clock`.
    fn note(
        &mut self,
        copied: &Copied,
        (written, bytes): (u64, u64),
        (clock, began): (&crate::os::OsClock, MonoTime),
    ) {
        let took = clock.now_mono().saturating_duration_since(began).as_nanos();
        let took = u64::try_from(took).unwrap_or(u64::MAX);
        if copied.kind == Kind::Merges {
            self.written += written;
        }
        let (synced, all, ns) = &mut self.kinds[kind_at(copied.kind)];
        *synced = true;
        *all = all.saturating_add(bytes);
        *ns = ns.saturating_add(took);
    }

    /// Counts what was noted: at a commit (`commit`), one commit for each kind synced.
    fn count(&self, commit: bool) {
        for (k, &(synced, bytes, ns)) in self.kinds.iter().enumerate() {
            if !synced {
                continue;
            }
            if commit {
                COMMITS[k].count();
            }
            if bytes > 0 {
                BYTES[k].count_by(bytes);
            }
            NS[k].count_by(ns);
        }
    }
}

/// Why no copy was made ([`import`]).
#[derive(Debug)]
pub(super) enum Uncopied {
    /// The process has no memory for the copy's base.
    NoMemory,
    /// rt refused the copy's block.
    Rt(rt::Error),
    /// rt answered no mapping of the copy's block.
    Unmapped,
}

impl std::fmt::Display for Uncopied {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Uncopied::NoMemory => f.write_str("no host memory for the copy's base"),
            Uncopied::Rt(error) => {
                write!(f, "metal2vulkan-runtime refused the copy's block: {error}")
            }
            Uncopied::Unmapped => {
                f.write_str("metal2vulkan-runtime mapped none of the copy's block")
            }
        }
    }
}

/// A copy of the `len` bytes of whole pages at `pages`, made on `device` (the module's docs), of
/// `kind`, at the GPU address `again` says where given (`super::buffer`'s docs, "An address taken
/// again"): its block, the pages' first byte at its start, the GPU's writes to it dropped at each
/// completion where the kind drops them ("Writes dropped", "Unchanging pages"), counted with its
/// KiB where it does. `release` runs as the copy goes ("Released"), after it stopped syncing. The
/// copy is held here until the caller's [`Fresh`] of the block goes, by which time an object the
/// caller made over it holds it ([`of`]). Else why none was made, `release` dropped unrun.
///
/// # Safety
///
/// The `len` bytes at `pages` are mapped readable until `release` runs, and writable too unless
/// the kind drops the GPU's writes.
pub(super) unsafe fn import(
    device: &rt::Device,
    (pages, len): (NonNull<u8>, u64),
    (kind, again): (Kind, Option<ImportCapture>),
    release: NoCopyDeallocator,
) -> Result<rt::Block, Uncopied> {
    let block = match again {
        None => {
            super::overlap::asking("a copy of imported pages", rt::MemoryClass::Shared, len);
            device.take_block(rt::MemoryClass::Shared, len)
        }
        Some(again) => {
            device.take_block_replayed(super::again::of(&again), &device.replay_identity())
        }
    };
    let block = block.map_err(Uncopied::Rt)?;
    let copy = block.contents.ok_or(Uncopied::Unmapped)?;
    let (id, taken, cap) = (block.id, block.clone(), block.len.to_usize());
    // SAFETY: the caller's; the block's `cap` bytes from `copy` are rt's mapping of it, 64 KiB
    // aligned and taken for the copy alone, mapped while a handle of it lives, which the copy
    // holds.
    let copied = unsafe { Copied::new(pages, len.to_usize(), kind, (copy, cap, Some(block))) };
    let copied = copied.ok_or(Uncopied::NoMemory)?;
    register_copied(copied, id, taken, len, kind, release)
}

/// A copy of the `len` bytes laid across the host page runs `runs`, made on `device` (as
/// [`import`]), reading and merging directly against each 4 KiB page in `runs` without remapping
/// them into a contiguous host virtual range. A single contiguous run uses [`Home::Contiguous`]
/// directly with no page-pointer table; multiple runs store one 4 KiB pointer per chunk
/// ([`Home::Scattered`]).
///
/// # Safety
///
/// Every `(ptr, run_len)` in `runs` has `run_len > 0` and a multiple of [`CHUNK`], `ptr` 8-byte
/// aligned, their lengths sum to `len`, and every byte remains mapped readable until `release`
/// runs (and writable unless `kind` drops the GPU's writes).
pub(super) unsafe fn import_runs(
    device: &rt::Device,
    runs: &[(NonNull<u8>, u64)],
    len: u64,
    (kind, again): (Kind, Option<ImportCapture>),
    release: NoCopyDeallocator,
) -> Result<rt::Block, Uncopied> {
    let total_chunks = usize::try_from(len / CHUNK.to_u64())
        .ok()
        .filter(|&n| n > 0 && len.is_multiple_of(CHUNK.to_u64()))
        .ok_or(Uncopied::NoMemory)?;
    let home = match runs {
        &[(ptr, run_len)] if run_len == len => Home::Contiguous(ptr),
        _ => {
            let mut pages = Vec::new();
            pages
                .try_reserve_exact(total_chunks)
                .map_err(|_| Uncopied::NoMemory)?;
            let mut seen = 0_u64;
            for &(ptr, run_len) in runs {
                if run_len == 0 || !run_len.is_multiple_of(CHUNK.to_u64()) {
                    return Err(Uncopied::NoMemory);
                }
                seen = seen.checked_add(run_len).ok_or(Uncopied::NoMemory)?;
                let count = run_len.to_usize() / CHUNK;
                for i in 0..count {
                    // SAFETY: `i * CHUNK < run_len`, lying within the run's mapped guest RAM.
                    let chunk_ptr = unsafe { NonNull::new_unchecked(ptr.as_ptr().add(i * CHUNK)) };
                    pages.push(chunk_ptr);
                }
            }
            if seen != len || pages.len() != total_chunks {
                return Err(Uncopied::NoMemory);
            }
            Home::Scattered(pages.into_boxed_slice())
        }
    };
    let block = match again {
        None => {
            super::overlap::asking("a copy of imported pages", rt::MemoryClass::Shared, len);
            device.take_block(rt::MemoryClass::Shared, len)
        }
        Some(again) => {
            device.take_block_replayed(super::again::of(&again), &device.replay_identity())
        }
    };
    let block = block.map_err(Uncopied::Rt)?;
    let copy = block.contents.ok_or(Uncopied::Unmapped)?;
    let (id, taken, cap) = (block.id, block.clone(), block.len.to_usize());
    // SAFETY: the caller guarantees every page in `runs` stays mapped until `release` runs; the
    // block's `cap` bytes from `copy` are rt's mapping, held by `Copied`.
    let copied = unsafe { Copied::new_home(home, len.to_usize(), kind, (copy, cap, Some(block))) };
    let copied = copied.ok_or(Uncopied::NoMemory)?;
    register_copied(copied, id, taken, len, kind, release)
}

/// Registers a freshly constructed [`Copied`] in [`COPIES`], counting its kind and live bytes.
fn register_copied(
    copied: Copied,
    id: rt::BlockId,
    taken: rt::Block,
    len: u64,
    kind: Kind,
    release: NoCopyDeallocator,
) -> Result<rt::Block, Uncopied> {
    let codes = match kind {
        Kind::Merges => None,
        Kind::Drops => Some((MADE_READ_ONLY_CODE, READ_ONLY_KIB_CODE)),
        Kind::Unchanging {
            copy_on_write: false,
        } => Some((MADE_UNCHANGING_CODE, UNCHANGING_KIB_CODE)),
        Kind::Unchanging {
            copy_on_write: true,
        } => Some((MADE_UNCHANGING_COW_CODE, UNCHANGING_COW_KIB_CODE)),
    };
    if let Some((made, kib)) = codes {
        crate::answer::count_measure(made);
        crate::answer::count_measure_by(kib, len.div_ceil(1024));
    }
    *copied.release.lock() = Some(release);
    let copied = Arc::new(copied);
    let entry = Entry {
        copy: Arc::downgrade(&copied),
        fresh: Some(copied),
    };
    let replaced = COPIES.lock().insert(id, entry);
    drop(replaced);
    LIVE.fetch_add(1, Ordering::Release);
    live_bytes_rose(taken.len);
    Ok(taken)
}

/// Whether a copy is live.
pub(super) fn any() -> bool {
    LIVE.load(Ordering::Acquire) > 0
}

/// Whether the block `id` is a live copy whose GPU writes are dropped ("Writes dropped").
pub(super) fn drops(id: rt::BlockId) -> bool {
    of(id).is_some_and(|copied| copied.kind.drops())
}

/// The live copy whose block is `id`, for an object made over it to hold ("Synced for the command
/// buffers that use it"); `None` where the block is no live copy.
pub(super) fn of(id: rt::BlockId) -> Option<Arc<Copied>> {
    if !any() {
        return None;
    }
    let copies = COPIES.lock();
    copies.get(&id).and_then(|entry| entry.copy.upgrade())
}

/// [`import`]'s hold of the copy just made in the block it names, which it lets go of as it
/// drops: the make that asked for the copy holds it by then where it made an object over it, and
/// else the copy goes with it ("Released").
pub(super) struct Fresh(pub(super) rt::BlockId);

impl Drop for Fresh {
    fn drop(&mut self) {
        if !any() {
            return;
        }
        let fresh = (COPIES.lock().get_mut(&self.0)).and_then(|entry| entry.fresh.take());
        drop(fresh);
    }
}

/// A tiled texture over a copy, shared by its views: whether its next use takes the bytes it lies
/// over (the module's docs, "For a tiled texture, at its takes alone").
pub(super) struct TiledOver {
    /// Whose take it is.
    take: Take,
    /// How many times its next use was to take the bytes: its make, and each call since that asks
    /// for a take ([`Self::asked`]).
    asked: AtomicU64,
    /// What `asked` was as rt last answered that it owed no take: rt is asked no more until the
    /// next.
    settled: AtomicU64,
}

/// Whose take a tiled texture's is.
enum Take {
    /// rt's, of its tiled form.
    Rt(rt::Texture),
    /// The platform's own (`super::tiled`).
    Own(Arc<Tiled>),
}

impl TiledOver {
    /// Of rt's tiled `texture`, or of one the platform takes itself as `own` says.
    pub(super) fn new(texture: &rt::Texture, own: Option<&Arc<Tiled>>) -> Arc<TiledOver> {
        Arc::new(TiledOver {
            take: match own {
                Some(own) => Take::Own(Arc::clone(own)),
                None => Take::Rt(texture.clone()),
            },
            asked: AtomicU64::new(1),
            settled: AtomicU64::new(0),
        })
    }

    /// rt was asked, before the call, to have its next use take the bytes again.
    pub(super) fn asked(&self) {
        self.asked.fetch_add(1, Ordering::AcqRel);
    }

    /// Whether it still owes a take, which the next command buffer of the device's queue order
    /// that uses it makes: rt's take clears it as that command buffer is submitted, after its
    /// commit synced the bytes. Where rt cannot answer, it does.
    fn owes(&self) -> bool {
        let texture = match &self.take {
            Take::Own(tiled) => return tiled.is_stale(),
            Take::Rt(texture) => texture,
        };
        // Read before rt's answer: a call that asks for a take meanwhile is counted past it.
        let asked = self.asked.load(Ordering::Acquire);
        if self.settled.load(Ordering::Acquire) == asked {
            return false;
        }
        let owes = !matches!(texture.contents_info(), Ok(Some(_)));
        if !owes {
            self.settled.store(asked, Ordering::Release);
        }
        owes
    }
}

/// Where a texture's bytes lie in its copy ([`texture_span`]): its buffer's offset in the copy's
/// block, and the buffer's bytes from there.
type Span = (u64, Range<u64>);

/// The tiled textures read over one copy, in order of first use. Keep
/// one read inline. Only a second distinct texture needs a vector.
#[derive(Clone, Default)]
enum TileReads<T> {
    #[default]
    Empty,
    One(T),
    Several(Vec<T>),
}

impl<T> TileReads<(Arc<T>, Option<Span>)> {
    /// Views can name the same tile. Keep its first span, even when absent.
    fn note(&mut self, tile: &Arc<T>, span: impl FnOnce() -> Option<Span>) {
        let seen = match self {
            Self::Empty => false,
            Self::One((first, _)) => Arc::ptr_eq(first, tile),
            Self::Several(all) => all.iter().any(|(held, _)| Arc::ptr_eq(held, tile)),
        };
        if seen {
            return;
        }
        let item = (Arc::clone(tile), span());
        *self = match std::mem::take(self) {
            Self::Empty => Self::One(item),
            Self::One(first) => Self::Several(vec![first, item]),
            Self::Several(mut all) => {
                all.push(item);
                Self::Several(all)
            }
        };
    }

    /// Visit each texture at the commit, when its take is checked.
    fn into_reads(self) -> impl Iterator<Item = (Arc<T>, Option<Span>)> {
        let (first, rest) = match self {
            Self::Empty => (None, Vec::new()),
            Self::One(one) => (Some(one), Vec::new()),
            Self::Several(all) => (None, all),
        };
        first.into_iter().chain(rest)
    }
}

/// A copy a command buffer uses, and the bytes of it its uses can read and can write ([`Used`]),
/// as ranges of the copy's bytes from its first, which is its block's.
#[derive(Clone)]
pub(super) struct CopyUse {
    /// The copy.
    copied: Arc<Copied>,
    /// The bytes its uses can read: the ranges they reach, or every byte for a use that reaches
    /// every byte ("By the bytes each use reaches").
    reads: Ranges,
    /// The bytes its uses can write: the ranges they reach, or every byte for a use that can
    /// write it and reaches every byte; none where its uses can only read it. Kept intact for
    /// `copy_in` even if [`refine_writes`] clears `writes_live`.
    writes: Ranges,
    /// Whether `writes` may actually be written by the GPU; cleared by [`refine_writes`] when rt
    /// proves no recorded command wrote the copy's block.
    writes_live: bool,
    /// The Managed buffers with a device copy over it whose uses the command buffer's encoders
    /// noted, each once: the ranges each holds pending join `reads` at the commit
    /// ([`take_named`]; the module's docs, "Named to a device copy").
    named: Vec<Arc<Pending>>,
    /// The tiled textures over it that its uses only read, each once, and the bytes each takes
    /// ([`texture_span`]), which join `reads` at the commit where it owes a take ([`Used::take`]).
    tiled: TileReads<(Arc<TiledOver>, Option<Span>)>,
}

impl CopyUse {
    /// Whether its uses reach no byte, name no buffer with a device copy and read no tiled
    /// texture.
    fn is_empty(&self) -> bool {
        self.reads.is_empty()
            && self.writes.is_empty()
            && self.named.is_empty()
            && matches!(self.tiled, TileReads::Empty)
    }

    /// The bytes of the copy that `bytes` from `offset` are, clamped to its length.
    fn within(copied: &Copied, offset: u64, bytes: &Range<u64>) -> Range<usize> {
        let at = |byte: u64| {
            offset
                .saturating_add(byte)
                .min(copied.len.to_u64())
                .to_usize()
        };
        at(bytes.start)..at(bytes.end)
    }

    /// Joins the bytes of each tiled texture that owes a take to those it reads, and counts the
    /// others ([`TILED_KEPT_CODE`]).
    fn take_tiled(&mut self) {
        for (texture, span) in std::mem::take(&mut self.tiled).into_reads() {
            if !texture.owes() {
                crate::answer::count_measure(TILED_KEPT_CODE);
                continue;
            }
            match span {
                Some((offset, bytes)) => {
                    let bytes = Self::within(&self.copied, offset, &bytes);
                    if !bytes.is_empty() {
                        self.reads.add(bytes);
                    }
                }
                None => self.reads = Ranges::All,
            }
        }
    }

    /// Whether this command buffer's GPU work can still write the copy after [`refine_writes`].
    fn is_written(&self) -> bool {
        self.writes_live && !self.writes.is_empty()
    }
}

/// The most disjoint runs of chunks a command buffer keeps for each of a copy's reads
/// and writes ([`Ranges`]) before falling back to a regular series of reads or the whole copy.
const MAX_RANGES: usize = 16;

/// Equally spaced rows of the same byte length, including both ends. Only a read of
/// [`Kind::Drops`] uses this form. Every row was clamped to the copy before it was added.
#[derive(Clone, Debug, PartialEq, Eq)]
struct ReadRows {
    // Keep the payload within the two words beside a Vec's capacity. A buffer's
    // length fits 32 bits (rt::MAX_BUFFER_LENGTH). Larger block offsets fall back.
    first: u32,
    width: u32,
    pitch: u32,
    last: u32,
}

impl ReadRows {
    /// The existing spans and the next form a regular series. At least a chunk of padding
    /// separates rows, so their rounded chunk ranges cannot overlap, even at a partial pitch.
    fn of(spans: &[Range<usize>], next: &Range<usize>) -> Option<Self> {
        let previous = spans.last()?;
        // Promote only a row that would overflow the table. A row touching the previous
        // one's final chunk still coalesces without needing another slot.
        if previous.end.div_ceil(CHUNK) >= next.start / CHUNK {
            return None;
        }
        let pitch = next.start.checked_sub(previous.start)?;
        if pitch.checked_sub(next.len())? < CHUNK {
            return None;
        }
        let mut at = next.start;
        for span in spans.iter().rev() {
            at = at.checked_sub(pitch)?;
            if span.start != at || span.len() != next.len() {
                return None;
            }
        }
        Some(Self {
            first: u32::try_from(spans.first()?.start).ok()?,
            width: u32::try_from(next.len()).ok()?,
            pitch: u32::try_from(pitch).ok()?,
            last: u32::try_from(next.start).ok()?,
        })
    }

    /// Appending one row costs one check, regardless of how many are already recorded.
    fn push(&mut self, range: &Range<usize>) -> bool {
        let Some(next) = self.last.checked_add(self.pitch) else {
            return false;
        };
        if range.len() != self.width.to_usize() || range.start != next.to_usize() {
            return false;
        }
        self.last = next;
        true
    }
}

/// The bytes of a copy a command buffer's uses reach, for reading or for writing ([`CopyUse`]).
#[derive(Clone, Debug, PartialEq, Eq)]
enum Ranges {
    /// Byte spans in the copy, by start, separated by at least one untouched chunk.
    /// A span may include padding within its chunks.
    Known(Vec<Range<usize>>),
    /// More than [`MAX_RANGES`] disjoint rows, for a read only.
    Rows(ReadRows),
    /// Every byte of the copy: a use that names no range (the module's docs, "Synced for the
    /// command buffers that use it"), or a range apart from [`MAX_RANGES`] others.
    All,
}

impl Ranges {
    /// No bytes.
    const EMPTY: Self = Self::Known(Vec::new());

    /// Whether it holds no byte.
    fn is_empty(&self) -> bool {
        matches!(self, Self::Known(ranges) if ranges.is_empty())
    }

    /// A read of a mutable read-only import can keep exact rows past the ordinary bound.
    /// Only the transition out of the full small table inspects earlier rows.
    fn add_read_only(&mut self, bytes: Range<usize>) {
        if let Self::Known(spans) = self
            && spans.len() == MAX_RANGES
            && let Some(rows) = ReadRows::of(spans, &bytes)
        {
            *self = Self::Rows(rows);
            return;
        }
        self.add(bytes);
    }

    /// Adds a nonempty range. Syncs visit whole chunks, so two ranges cost one slot
    /// unless a whole untouched chunk lies between them. Keep the byte offsets for
    /// the ranges a refused commit gives back to a Managed buffer ([`Taken::give_back`]).
    fn add(&mut self, bytes: Range<usize>) {
        if let Self::Rows(rows) = self {
            if !rows.push(&bytes) {
                *self = Self::All;
            }
            return;
        }
        let Self::Known(ranges) = self else { return };
        let start = bytes.start / CHUNK;
        let past = bytes.end.div_ceil(CHUNK);
        let first = ranges.partition_point(|range| range.end.div_ceil(CHUNK) < start);
        let count = ranges[first..].partition_point(|range| range.start / CHUNK <= past);
        if count == 0 {
            if ranges.len() == MAX_RANGES {
                *self = Self::All;
            } else {
                ranges.insert(first, bytes);
            }
            return;
        }
        let last = first + count - 1;
        ranges[first] = bytes.start.min(ranges[first].start)..bytes.end.max(ranges[last].end);
        ranges.drain(first + 1..last + 1);
    }

    /// The union of two sets, rounded out to chunks. Ranges in separate sets can touch the same
    /// chunk even when their bytes do not.
    fn chunks<'a>(
        &'a self,
        other: &'a Self,
        len: usize,
    ) -> impl Iterator<Item = Range<usize>> + 'a {
        let (mut first, mut second, mut whole, stride) = match (self, other) {
            (Self::Rows(rows), Self::Known(writes)) if writes.is_empty() => {
                (&[][..], &[][..], None, Some(rows))
            }
            (Self::Known(first), Self::Known(second)) => (&first[..], &second[..], None, None),
            _ => (&[][..], &[][..], Some(0..len / CHUNK), None),
        };
        // The same cursor is the next row's byte offset or the previous run's end
        // in chunks. Even the last row plus its pitch fits usize on our 64-bit targets.
        let mut end = stride.map_or(0, |rows| rows.first.to_usize());
        std::iter::from_fn(move || {
            if let Some(rows) = stride {
                let at = end;
                if at > rows.last.to_usize() {
                    return None;
                }
                end += rows.pitch.to_usize();
                return Some(at / CHUNK..(at + rows.width.to_usize()).div_ceil(CHUNK));
            }
            if whole.is_some() {
                return whole.take();
            }
            while let Some(next) = match (first.first(), second.first()) {
                (Some(a), Some(b)) if a.start <= b.start => first.split_off_first(),
                (_, Some(_)) => second.split_off_first(),
                _ => first.split_off_first(),
            } {
                let start = end.max(next.start / CHUNK);
                let past = next.end.div_ceil(CHUNK);
                if start < past {
                    end = past;
                    return Some(start..past);
                }
            }
            None
        })
    }
}

/// The copies a command buffer uses, each once, with the ranges it can read or write ("Synced
/// for the command buffers that use it"), noted by its encoders as they set or declare an object
/// over one, and taken at its commit.
#[derive(Clone, Default)]
pub struct Used(Arc<Mutex<Vec<CopyUse>>>);

impl Used {
    /// Whether the command buffer uses no copy.
    pub(super) fn is_empty(&self) -> bool {
        self.0.lock().is_empty()
    }

    /// The command buffer uses `copied`, where it is a copy (an object over none holds `None`), in
    /// a use that can write it where `writes`.
    pub(super) fn add(&self, copied: Option<&Arc<Copied>>, writes: bool) {
        let Some(copied) = copied else {
            return;
        };
        self.note(copied, |u| {
            u.reads = Ranges::All;
            if writes {
                u.writes = Ranges::All;
            }
        });
    }

    /// Notes `note` of the command buffer's use of `copied`, its first or one more; a first that
    /// reaches no byte, names no buffer with a device copy and reads no tiled texture is not kept.
    fn note(&self, copied: &Arc<Copied>, note: impl FnOnce(&mut CopyUse)) {
        let mut used = self.0.lock();
        match used.iter_mut().find(|u| Arc::ptr_eq(&u.copied, copied)) {
            Some(u) => note(u),
            None => {
                let mut use_ = CopyUse {
                    copied: Arc::clone(copied),
                    reads: Ranges::EMPTY,
                    writes: Ranges::EMPTY,
                    writes_live: true,
                    named: Vec::new(),
                    tiled: TileReads::Empty,
                };
                note(&mut use_);
                if !use_.is_empty() {
                    used.push(use_);
                }
            }
        }
    }

    /// The command buffer uses a Managed buffer with a device copy over `copied`, whose ranges
    /// named and not yet taken are `pending`: its commit reads them ([`take_named`]; the module's
    /// docs, "Named to a device copy").
    fn note_named(&self, copied: &Arc<Copied>, pending: &Arc<Pending>) {
        self.note(copied, |u| {
            if !u.named.iter().any(|named| Arc::ptr_eq(named, pending)) {
                u.named.push(Arc::clone(pending));
            }
        });
    }

    /// The command buffer's blit reads `ranges` of `buffer`'s bytes, or writes them where
    /// `writes`: those ranges of its copy, where it lies over one, from the buffer's offset in
    /// its block, the copy's first byte being the block's, whether the buffer is the copy's own,
    /// a heap's in it or a pinned buffer in it. Of a Managed buffer with a device copy, whose
    /// work reads and writes the device copy, the ranges named to it and not yet taken alone
    /// (the module's docs, "Named to a device copy").
    pub(super) fn buffer_ranges(
        &self,
        buffer: &RtBuffer,
        writes: bool,
        ranges: impl IntoIterator<Item = Range<u64>>,
    ) {
        let Some(copied) = buffer.copied() else {
            return;
        };
        if let Some(pending) = buffer.pending() {
            self.note_named(copied, pending);
            return;
        }
        self.add_ranges(copied, writes, buffer.rt().offset(), ranges);
    }

    /// The command buffer reads, or writes where `writes`, `ranges` of the bytes from `offset` of
    /// `copied`, clamped to its length, each joined with those noted before (`Ranges::add`).
    fn add_ranges(
        &self,
        copied: &Arc<Copied>,
        writes: bool,
        offset: u64,
        ranges: impl IntoIterator<Item = Range<u64>>,
    ) {
        self.note(copied, |u| {
            let used = if writes { &mut u.writes } else { &mut u.reads };
            for bytes in ranges {
                if *used == Ranges::All {
                    break;
                }
                let bytes = CopyUse::within(copied, offset, &bytes);
                if !bytes.is_empty() {
                    if !writes && copied.kind == Kind::Drops {
                        used.add_read_only(bytes);
                    } else {
                        used.add(bytes);
                    }
                }
            }
        });
    }

    /// The command buffer reads, or writes where `writes`, the bytes `span` names of `copied`,
    /// its range from its offset ([`Self::add_ranges`]); every byte where `span` is `None`.
    fn add_span(&self, copied: &Arc<Copied>, writes: bool, span: Option<Span>) {
        match span {
            Some((offset, range)) => {
                self.add_ranges(copied, writes, offset, std::iter::once(range));
            }
            None => self.add(Some(copied), writes),
        }
    }

    /// The command buffer uses `buffer` where its work can write it (bound to a shader's slot, a
    /// visibility result buffer): its bytes in its copy, where it lies over one
    /// ([`Self::buffer_ranges`]).
    pub(super) fn buffer(&self, buffer: &RtBuffer) {
        self.buffer_ranges(buffer, true, std::iter::once(0..buffer.byte_length()));
    }

    /// The command buffer synchronizes `buffer` (`synchronizeResource:`): every byte of it in
    /// its copy, where it lies over one, in a use that writes them, for rt's copy of a device
    /// copy into them; the ranges named to it and not yet taken too, where it has a device copy
    /// (the module's docs, "Named to a device copy").
    pub(super) fn buffer_synchronized(&self, buffer: &RtBuffer) {
        let Some(copied) = buffer.copied() else {
            return;
        };
        if let Some(pending) = buffer.pending() {
            self.note_named(copied, pending);
        }
        self.buffer_whole(copied, buffer);
    }

    /// Every byte of `buffer`, which lies over `copied`, in a use that writes them.
    fn buffer_whole(&self, copied: &Arc<Copied>, buffer: &RtBuffer) {
        let whole = std::iter::once(0..buffer.byte_length());
        self.add_ranges(copied, true, buffer.rt().offset(), whole);
    }

    /// The command buffer's work reads `buffer` alone (as indices, as an indirect or tessellation
    /// factor buffer): its bytes in its copy, where it lies over one ([`Self::buffer_ranges`]).
    pub(super) fn buffer_read(&self, buffer: &RtBuffer) {
        self.buffer_ranges(buffer, false, std::iter::once(0..buffer.byte_length()));
    }

    /// The command buffer's work uses `texture`, writing where `writes`: the bytes of its copy it
    /// lies over, where it lies over a buffer that lives ([`texture_span`]), from the buffer's
    /// offset in the copy's block; every byte of the copy where it lies over no buffer (a heap's
    /// texture) or over one that went. Over a Managed buffer with a device copy, whose work reads
    /// and writes the device copy, the ranges named to the buffer and not yet taken alone (the
    /// module's docs, "Named to a device copy"). Of a tiled texture it does not write, those bytes
    /// at the commit where it owes a take then (the module's docs, "For a tiled texture, at its
    /// takes alone").
    pub(super) fn texture(&self, texture: &super::texture::RtTexture, writes: bool) {
        let Some(copied) = texture.copied() else {
            return;
        };
        let over = texture.over().and_then(|(buffer, _)| buffer.upgrade());
        if let Some(pending) = over.as_ref().and_then(|buffer| buffer.pending()) {
            self.note_named(copied, pending);
            return;
        }
        if let Some(tiled) = texture.tiled_over().filter(|_| !writes) {
            self.note(copied, |u| {
                u.tiled.note(tiled, || Self::span_of(texture));
            });
            return;
        }
        self.texture_bytes(copied, texture, writes);
    }

    /// The command buffer synchronizes `texture` (`synchronizeResource:`,
    /// `synchronizeTexture:slice:level:`): the bytes of its copy it lies over ([`Self::texture`]),
    /// in a use that writes them, for rt's copy into them; the ranges named to the buffer it lies
    /// over and not yet taken too, where that buffer has a device copy (the module's docs, "Named
    /// to a device copy").
    pub(super) fn texture_synchronized(&self, texture: &super::texture::RtTexture) {
        let Some(copied) = texture.copied() else {
            return;
        };
        let over = texture.over().and_then(|(buffer, _)| buffer.upgrade());
        if let Some(pending) = over.as_ref().and_then(|buffer| buffer.pending()) {
            self.note_named(copied, pending);
        }
        self.texture_bytes(copied, texture, true);
    }

    /// The bytes of `copied` that `texture`, which lies over it, lies over ([`texture_span`]),
    /// writing where `writes`.
    fn texture_bytes(
        &self,
        copied: &Arc<Copied>,
        texture: &super::texture::RtTexture,
        writes: bool,
    ) {
        self.add_span(copied, writes, Self::span_of(texture));
    }

    /// The bytes of its copy `texture` lies over ([`texture_span`]).
    fn span_of(texture: &super::texture::RtTexture) -> Option<Span> {
        let over = texture.over().and_then(|(buffer, bytes)| {
            let buffer = buffer.upgrade()?;
            Some((buffer.rt().offset(), buffer.byte_length(), bytes))
        });
        texture_span(over, texture.is_two_plane())
    }

    /// The command buffer uses `heap`, whose resources its work can write: its copy, where it lies
    /// over one.
    pub(super) fn heap(&self, heap: &RtHeap) {
        self.add(heap.copied(), true);
    }

    /// The command buffer declares `resource` for `usage` (`useResource:usage:`): its byte span
    /// within its copy, where it lies over one, in a use that can write it unless `usage` is reads
    /// alone (`MTLResourceUsageRead`, `Sample`).
    pub(super) fn resource(&self, resource: &ResourceRef<'_, RtPlatform>, usage: u64) {
        let reads_alone = usage != 0 && usage & !(USAGE_READ | USAGE_SAMPLE) == 0;
        match resource {
            ResourceRef::Buffer(buffer) if reads_alone => self.buffer_read(buffer),
            ResourceRef::Buffer(buffer) => self.buffer(buffer),
            ResourceRef::Texture(texture) => self.texture(texture, !reads_alone),
            ResourceRef::Icb(_) => {}
        }
    }

    /// The command buffer is of the process whose escaped copies are `escapes`: it uses each
    /// copy `escapes` holds now, writing where `writes` ("And for every command buffer of its
    /// process once it escaped"). Those copies, each once, for its commit to declare ([`declare`]).
    pub(super) fn escaped(
        &self,
        escapes: &crate::core::platform::command::EscapedCopies,
        writes: bool,
    ) -> Vec<Arc<Copied>> {
        let mut escaped = Vec::new();
        for copy in escapes.copies() {
            if let Ok(copied) = copy.downcast::<Copied>() {
                self.add(Some(&copied), writes);
                escaped.push(copied);
            }
        }
        escaped
    }

    /// The copies used, taken as the command buffer commits: none is used since. One whose uses
    /// all read tiled textures that owe no take is not among them.
    pub(super) fn take(&self) -> Vec<CopyUse> {
        let mut used = std::mem::take(&mut *self.0.lock());
        used.retain_mut(|u| {
            u.take_tiled();
            !u.is_empty()
        });
        used
    }
}

/// Demotes each copy's `writes` to read-only where `rt` proved this command buffer never writes
/// the copy's block (the module's docs, "Refined by what rt's recorded commands actually write").
pub(super) fn refine_writes(copies: &mut [CopyUse], rt: &rt::CommandBuffer, writes_unbound: bool) {
    refine_writes_with(copies, writes_unbound, |copied| {
        copied.block().is_none_or(|block| rt.wrote_block(block.id))
    });
}

/// [`refine_writes`] parameterised by `writes_unbound` and `written`, for unit testing without a
/// Vulkan device.
fn refine_writes_with(
    copies: &mut [CopyUse],
    writes_unbound: bool,
    mut written: impl FnMut(&Copied) -> bool,
) {
    if writes_unbound {
        return;
    }
    for u in copies.iter_mut() {
        if u.is_written() && !written(&u.copied) {
            u.writes_live = false;
        }
    }
}

/// Declares to rt each of `escaped`, the escaped copies a commit of `commands` syncs (the
/// module's docs, "Declared to rt"): when `writes` is true, rt's `use_heap` of each one's block in
/// a serial compute encoder with no dispatch; when false, rt's `declare_read_block` directly on
/// `commands` (flushed before submission, no completion invalidate). Then counted
/// ([`DECLARATIONS_CODE`], [`DECLARING_COMMITS_CODE`]). Nothing where none holds a block of rt's.
/// Err: rt's refusal of the encoder or of a declaration (a command buffer committed, an encoder
/// open), which refuses the commit as well.
pub(super) fn declare(
    commands: &rt::CommandBuffer,
    escaped: &[Arc<Copied>],
    writes: bool,
) -> Result<(), rt::Error> {
    let blocks: Vec<rt::BlockId> = (escaped.iter())
        .filter_map(|copied| copied.block().map(|block| block.id))
        .collect();
    if blocks.is_empty() {
        return Ok(());
    }
    if writes {
        let mut encoder = commands.compute_command_encoder(rt::DispatchType::Serial)?;
        for &id in &blocks {
            encoder.use_heap(id)?;
        }
        encoder.end_encoding();
    } else {
        for &id in &blocks {
            commands.declare_read_block(id)?;
        }
    }
    DECLARATIONS.count_by(blocks.len().to_u64());
    DECLARING_COMMITS.count();
    Ok(())
}

/// Whether the completion of the command buffer that uses `copies` has one to sync
/// ([`merging`]): a use that can write a copy whose GPU writes reach its pages, which it merges
/// back, or one of unchanging pages, which it writes again. A copy of other read-only pages is
/// synced at the commits instead ("Writes dropped").
pub(super) fn writes(copies: &[CopyUse]) -> bool {
    copies
        .iter()
        .any(|u| u.is_written() && u.copied.kind != Kind::Drops)
}

/// Counts a render pass `sel` made whose attachments lie in the blocks `blocks` where one is a
/// live copy whose GPU writes are dropped ([`STORE_OUTS_CODE`]); the process's first with a line.
pub(super) fn store_outs(sel: &'static str, mut blocks: impl Iterator<Item = rt::BlockId>) {
    if !any() || !blocks.any(drops) {
        return;
    }
    counted!(
        warn, STORE_OUTS_CODE, target: super::TARGET,
        "{sel}: a render pass stores into a texture over pages whose GPU writes are dropped; \
         the store is dropped with them, as the 5300M and the UHD 630 drop it, where the M3 \
         Max's GPU faults it ({STORE_OUTS_CODE}), counted from here"
    );
}

/// Writes into each of `copies`, those a command buffer uses, the bytes the CPU changed in its
/// pages since they last agreed, or, into a copy of pages whose GPU writes are dropped, the chunks
/// its uses reach or the whole of the pages ("Writes dropped"), gives each chunk a use that can
/// write it reaches its base where it has none ("The base"), and counts them: at its commit,
/// before rt is handed it. Nothing where it uses none. [`NoBase`] where the process has no memory
/// for the base of one it can write: rt is not to be handed it.
pub(super) fn copy_in(copies: &[CopyUse]) -> Result<(), NoBase> {
    sync_in(copies, true)
}

/// The process has no memory for the base of a copy about to be written ("The base"): the write is
/// not to be made, as the bytes it writes would be lost. Counted ([`NO_BASE_CODE`]) as it is made.
#[derive(Debug)]
#[must_use = "the write it was asked for is not to be made"]
pub(super) struct NoBase(());

impl NoBase {
    /// Of a copy of `len` bytes; the process's first with a line.
    fn of(len: usize) -> NoBase {
        counted!(
            warn, NO_BASE_CODE, target: super::TARGET,
            "the host has no memory left for a second copy of {len} bytes of the guest's that the \
             GPU was to write: the work is refused, and fails in the guest as out of memory; each \
             is counted from here ({NO_BASE_CODE})"
        );
        NoBase(())
    }

    /// As rt's refusal for want of the host's memory.
    pub(super) fn error(&self) -> rt::Error {
        rt::Error::Vulkan {
            call: "the base of a copy of host pages",
            result: ash::vk::Result::ERROR_OUT_OF_HOST_MEMORY,
        }
    }
}

/// That a copy's base has its memory ([`Copied::room`]), which a sync for a use that can write the
/// copy asks for, so no such use is synced without it.
#[derive(Clone, Copy)]
struct Room(());

/// [`copy_in`] at a commit (`commit`), counted as one, or before a write of the CPU's through rt
/// ([`before_cpu_write`]), counted as a commit's copy in is, as no commit.
fn sync_in(copies: &[CopyUse], commit: bool) -> Result<(), NoBase> {
    if copies.is_empty() {
        return Ok(());
    }
    if copies
        .iter()
        .all(|u| matches!(u.copied.kind, Kind::Unchanging { .. }))
    {
        if commit {
            let at = kind_at(Kind::Unchanging {
                copy_on_write: false,
            });
            COMMITS[at].count();
        }
        return Ok(());
    }
    // Every base's memory first, so a refused commit has synced nothing.
    for u in copies.iter().filter(|u| u.is_written()) {
        u.copied.room()?;
    }
    let clock = crate::os::OsClock::new();
    let began = clock.now_mono();
    let mut tally = Tally::default();
    for u in copies {
        if matches!(u.copied.kind, Kind::Unchanging { .. }) {
            tally.kinds[kind_at(u.copied.kind)].0 = true;
            continue;
        }
        // Uses of Managed buffers with a device copy alone, none of whose ranges was pending.
        if u.reads.is_empty() && u.writes.is_empty() {
            continue;
        }
        let at = clock.now_mono();
        // A write needs the pre-submit CPU bytes in the base too. Otherwise merge_back
        // would see those bytes as CPU writes made during the submission.
        let chunks = u.reads.chunks(&u.writes, u.copied.len);
        let writes = match u.is_written() {
            true => Some((&u.writes, u.copied.room()?)),
            false => None,
        };
        let copied_in = u.copied.copy_in_use(chunks, writes);
        tally.note(&u.copied, copied_in, (&clock, at));
        if matches!(u.reads, Ranges::Rows(_)) && copied_in.1 < u.copied.len.to_u64() {
            let kept = u.copied.len.to_u64() - copied_in.1;
            crate::answer::count_measure_by(ROWS_SAVED_BYTES_CODE, kept);
        }
    }
    tally.count(commit);
    synced(&IN_BYTES, tally.written, &clock, began);
    Ok(())
}

/// Before rt writes `texture`'s bytes on the CPU outside any command buffer (`replaceRegion:`),
/// where it lies over a copy: the chunks it lies over are synced as a commit's use that can
/// write them syncs them, so each has its base, and the bytes written stay in the copy until a
/// completion whose work can write them writes them into the pages (the module's docs, "Written
/// on the CPU through rt"). [`NoBase`] where the process has no memory for its base: rt is not to
/// write the texture.
pub(super) fn before_cpu_write(texture: &super::texture::RtTexture) -> Result<(), NoBase> {
    let Some(copied) = texture.copied() else {
        return Ok(());
    };
    let used = Used::default();
    used.texture_bytes(copied, texture, true);
    sync_in(&used.take(), false)
}

/// Tracks writing commits in flight over [`Kind::Drops`] copies so their `writers_in_flight` count
/// is always released when the command buffer completes or is dropped on a refused commit.
struct InFlightDrops(Vec<Arc<Copied>>);

impl InFlightDrops {
    fn new(copies: &[CopyUse]) -> InFlightDrops {
        let tracked: Vec<Arc<Copied>> = copies
            .iter()
            .filter(|u| u.is_written() && u.copied.kind == Kind::Drops)
            .map(|u| {
                u.copied.writers_in_flight.fetch_add(1, Ordering::AcqRel);
                u.copied.gpu_dirty.store(true, Ordering::Release);
                Arc::clone(&u.copied)
            })
            .collect();
        InFlightDrops(tracked)
    }
}

impl Drop for InFlightDrops {
    fn drop(&mut self) {
        for copied in &self.0 {
            copied.gpu_dirty.store(true, Ordering::Release);
            copied.writers_in_flight.fetch_sub(1, Ordering::AcqRel);
        }
    }
}

/// A Managed buffer at `offset` in `copied`'s block, of which rt keeps a device copy, named
/// `bytes` of its own changed (`didModifyRange:`): the chunks of the pages they reach are copied in
/// now ([`Copied::copy_in`]), before rt is told, as at a commit that reads them, and counted as a
/// commit's copy in is, as no commit. rt copies the bytes named from the copy into its device copy
/// at the first commit of a command buffer that names the buffer, which syncs them again as they
/// are pending ([`Pending`]; the module's docs, "Named to a device copy").
pub(super) fn modified(copied: &Copied, offset: u64, bytes: Range<u64>) {
    let at = |byte: u64| {
        offset
            .saturating_add(byte)
            .min(copied.len.to_u64())
            .to_usize()
    };
    let bytes = at(bytes.start)..at(bytes.end);
    if bytes.is_empty() {
        return;
    }
    let mut named = Ranges::EMPTY;
    named.add(bytes);
    let clock = crate::os::OsClock::new();
    let began = clock.now_mono();
    let mut tally = Tally::default();
    let copied_in = copied.copy_in(named.chunks(&Ranges::EMPTY, copied.len));
    tally.note(copied, copied_in, (&clock, began));
    tally.count(false);
    synced(&IN_BYTES, tally.written, &clock, began);
}

/// A Managed buffer of which rt keeps a device copy, about to be made at `offset` in `copied`'s
/// block, a copy made before it, with its first `length` bytes the pages': they are copied in now,
/// before rt hears of the buffer, as at a name ([`modified`]), since rt fills its device copy with
/// them from the copy at the next commit of any command buffer, which need not use it (the
/// module's docs, "Named to a device copy").
pub(super) fn made(copied: &Copied, offset: u64, length: u64) {
    modified(copied, offset, 0..length);
}

/// The ranges named to a Managed buffer's device copy and not yet taken (`didModifyRange:`), as
/// ranges of the bytes of the copy it lies over from the copy's first: the buffer's own
/// (`RtBuffer::pending`), which go with it, taken into the bytes a use of it reads at the next
/// commit whose command buffer uses it ([`take_named`]; the module's docs, "Named to a device
/// copy").
pub(super) struct Pending {
    /// The buffer's bytes in the copy, which ranges apart from [`MAX_RANGES`] others become.
    span: Range<usize>,
    /// The ranges named and not yet taken, by start, never every byte of the copy.
    named: Mutex<Ranges>,
}

impl Pending {
    /// None pending, for the buffer of `length` bytes at `offset` in `copied`'s block.
    pub(super) fn new(copied: &Copied, offset: u64, length: u64) -> Pending {
        let at = |byte: u64| byte.min(copied.len.to_u64()).to_usize();
        Pending {
            span: at(offset)..at(offset.saturating_add(length)),
            named: Mutex::new(Ranges::EMPTY),
        }
    }

    /// `bytes` of the buffer's own named, after rt was told.
    pub(super) fn name(&self, bytes: Range<u64>) {
        let at = |byte: u64| {
            self.span
                .start
                .saturating_add(byte.to_usize())
                .min(self.span.end)
        };
        let bytes = at(bytes.start)..at(bytes.end);
        if !bytes.is_empty() {
            self.add(&Ranges::Known(vec![bytes]));
        }
    }

    /// `ranges`, ranges of the copy's bytes in the buffer's, pending: the buffer's every byte,
    /// where they lie apart from [`MAX_RANGES`] others.
    fn add(&self, ranges: &Ranges) {
        let mut named = self.named.lock();
        let Ranges::Known(ranges) = ranges else {
            *named = Ranges::Known(vec![self.span.clone()]);
            return;
        };
        for bytes in ranges {
            named.add(bytes.clone());
        }
        if *named == Ranges::All {
            *named = Ranges::Known(vec![self.span.clone()]);
        }
    }

    /// The ranges pending, taken: none is pending since.
    fn take(&self) -> Ranges {
        std::mem::replace(&mut *self.named.lock(), Ranges::EMPTY)
    }
}

/// The ranges a commit took of the buffers its uses name ([`take_named`]), for a commit rt
/// refuses to name again.
#[must_use = "a commit rt refuses gives them back"]
pub(super) struct Taken(Vec<(Arc<Pending>, Ranges)>);

impl Taken {
    /// Names again what was taken, for the next commit that uses each buffer: rt's commit was
    /// refused, and rt's ranges are named still.
    pub(super) fn give_back(self) {
        for (pending, ranges) in self.0 {
            pending.add(&ranges);
        }
    }
}

/// At a commit, before rt is handed its command buffer: the ranges pending of each Managed buffer
/// with a device copy that `copies`, its uses, name ([`CopyUse::named`]), taken into the bytes the
/// use of its copy reads, as rt takes them into the device copy at this commit, the first that
/// names the buffer since they were named (the module's docs, "Named to a device copy"). What was
/// taken, for [`Taken::give_back`].
pub(super) fn take_named(copies: &mut [CopyUse]) -> Taken {
    let mut taken = Vec::new();
    for u in copies.iter_mut() {
        for pending in std::mem::take(&mut u.named) {
            let ranges = pending.take();
            let Ranges::Known(list) = &ranges else {
                continue;
            };
            if list.is_empty() {
                continue;
            }
            for bytes in list {
                u.reads.add(bytes.clone());
            }
            taken.push((pending, ranges));
        }
    }
    Taken(taken)
}

/// The merge, to run first of a command buffer's completed handlers, that writes back into the
/// pages of each of `copies`, those it uses, that a use of it can write the bytes the GPU changed in
/// the copy, or writes the whole of one of unchanging pages again from them (the module's docs),
/// and that holds every one of `copies` until it ran ("Released"); `None` where it uses none.
/// Where `flights`, its device's, has seen a reset begin or end since `resets`, the count as the
/// command buffer was made, it writes nothing back into the pages ("Not after a reset").
pub(super) fn merging(
    copies: &[CopyUse],
    flights: Arc<super::fault::Flights>,
    resets: u64,
) -> Option<impl FnOnce() + Send + 'static> {
    if copies.is_empty() {
        return None;
    }
    let tracked = InFlightDrops::new(copies);
    let copies = copies.to_vec();
    Some(move || {
        merge_back(&copies, flights.resets() != resets);
        drop(tracked);
    })
}

/// Writes back into the pages of each of `copies` that a use of it can write the bytes the GPU
/// changed in the copy, and writes the whole of a copy of unchanging pages again from them, and
/// counts them; of the others, a copy of read-only pages that may change among them, nothing.
/// After a reset (`reset`), it leaves the first kind's pages as they are, counting each
/// ([`SKIPPED_AT_RESET_CODE`]), the process's first with a line.
fn merge_back(copies: &[CopyUse], reset: bool) {
    if !writes(copies) {
        return;
    }
    let clock = crate::os::OsClock::new();
    let began = clock.now_mono();
    let mut tally = Tally::default();
    let mut skipped = 0_u64;
    for u in copies.iter().filter(|u| u.is_written()) {
        let at = clock.now_mono();
        let bytes = match u.copied.kind {
            Kind::Merges if reset => {
                skipped += 1;
                continue;
            }
            Kind::Merges => u
                .copied
                .merge_back(u.writes.chunks(&Ranges::EMPTY, u.copied.len)),
            Kind::Drops => continue,
            Kind::Unchanging { .. } => (u.copied.copy_whole(), u.copied.len.to_u64()),
        };
        tally.note(&u.copied, bytes, (&clock, at));
    }
    tally.count(false);
    let (merged, _, ns) = tally.kinds[kind_at(Kind::Merges)];
    if merged {
        MERGE_NS.count_by(ns);
    }
    synced(&BACK_BYTES, tally.written, &clock, began);
    if skipped > 0 {
        crate::answer::count_kind_by(SKIPPED_AT_RESET_CODE, skipped);
        if first_time!() {
            log::info!(
                target: super::TARGET,
                "a command buffer made before the device's reset completed after it: the GPU's \
                 writes to the guest's pages it copied are not written back, as the pages are \
                 the rebooted guest's ({SKIPPED_AT_RESET_CODE}), counted from here"
            );
        }
    }
}

/// Counts a sync's `written` bytes by `counter`, and its time since `began` on `clock`.
fn synced(counter: &'static Counter, written: u64, clock: &crate::os::OsClock, began: MonoTime) {
    counter.count_by(written);
    let took = clock.now_mono().saturating_duration_since(began).as_nanos();
    SYNC_NS.count_by(u64::try_from(took).unwrap_or(u64::MAX));
}

/// A copy's base (the module's docs, "The base"), in a module of its own, whose words, which hold
/// no value until their chunk is given its base, are reached only through its table of the chunks
/// given theirs.
mod base {
    use std::mem::MaybeUninit;

    use super::WORDS;

    /// The words a mark fills in the tests until their chunk is given its base, so a read of a
    /// chunk given none would change what a sync writes and counts
    /// (`a_chunk_with_no_base_is_never_read_as_one`).
    #[cfg(test)]
    const UNGIVEN: u64 = 0x5a5a_5a5a_5a5a_5a5a;

    /// For each chunk of a copy's pages, the bytes the pages and the copy last agreed on, where a
    /// use that can write the copy has reached the chunk.
    pub(super) struct Base {
        /// How many chunks this copy has; 0 for a copy whose GPU writes are dropped.
        chunks: usize,
        /// A word per 8 bytes of the pages, none until [`Self::room`] takes them, a chunk's
        /// [`WORDS`] written as it is given its base and never read before.
        words: Box<[MaybeUninit<u64>]>,
        /// By chunk, whether it was given its base: none until [`Self::room`].
        given: Box<[bool]>,
        /// How many chunks were given theirs.
        made: usize,
    }

    impl Base {
        /// The base of `chunks` chunks, none given its base, with no memory until [`Self::room`]
        /// takes it. `None` where `chunks * WORDS` overflows `usize`.
        pub(super) fn new(chunks: usize) -> Option<Base> {
            let _ = chunks.checked_mul(WORDS)?;
            Some(Base {
                chunks,
                words: Box::new([]),
                given: Box::new([]),
                made: 0,
            })
        }

        /// Takes the memory of its chunks' bases, where it has not yet: whether it has it, as one
        /// of no chunks does. Asked before a chunk is given its base, which needs it.
        pub(super) fn room(&mut self) -> bool {
            if self.words.len() == self.chunks * WORDS {
                return true;
            }
            #[cfg(test)]
            if super::NO_MEMORY.get() {
                return false;
            }
            let Some(total_words) = self.chunks.checked_mul(WORDS) else {
                return false;
            };
            let mut words: Vec<MaybeUninit<u64>> = Vec::new();
            if words.try_reserve_exact(total_words).is_err() {
                return false;
            }
            // SAFETY: the capacity holds the words, which as `MaybeUninit` need no value.
            unsafe { words.set_len(total_words) };
            #[cfg(test)]
            words.fill(MaybeUninit::new(UNGIVEN));
            let mut given = Vec::new();
            if given.try_reserve_exact(self.chunks).is_err() {
                return false;
            }
            given.resize(self.chunks, false);
            self.words = words.into_boxed_slice();
            self.given = given.into_boxed_slice();
            true
        }

        /// How many chunks it is of.
        #[cfg(test)]
        pub(super) fn chunks(&self) -> usize {
            self.chunks
        }

        /// Whether the backing arrays have been allocated (for the tests).
        #[cfg(test)]
        pub(super) fn is_allocated(&self) -> bool {
            !self.words.is_empty()
        }

        /// How many chunks were given their base.
        pub(super) fn made(&self) -> usize {
            self.made
        }

        /// Whether `chunk` was given its base.
        pub(super) fn is_given(&self, chunk: usize) -> bool {
            self.given.get(chunk) == Some(&true)
        }

        /// `chunk`'s base, where it was given one.
        pub(super) fn of(&mut self, chunk: usize) -> Option<&mut [u64; WORDS]> {
            if !self.is_given(chunk) {
                return None;
            }
            let words = self.words.get_mut(chunk * WORDS..(chunk + 1) * WORDS)?;
            // SAFETY: a chunk given its base had its `WORDS` words written whole (`give`), and
            // `[MaybeUninit<u64>; WORDS]` has `[u64; WORDS]`'s layout.
            Some(unsafe { &mut *words.as_mut_ptr().cast::<[u64; WORDS]>() })
        }

        /// Gives `chunk` its base, `bytes`, where it has none: whether it did. Its memory was taken
        /// before ([`Self::room`]).
        pub(super) fn give(&mut self, chunk: usize, bytes: &[u64; WORDS]) -> bool {
            if chunk >= self.chunks || self.is_given(chunk) {
                return false;
            }
            let Some(words) = self.words.get_mut(chunk * WORDS..(chunk + 1) * WORDS) else {
                return false;
            };
            for (word, &value) in words.iter_mut().zip(bytes) {
                *word = MaybeUninit::new(value);
            }
            if let Some(given) = self.given.get_mut(chunk) {
                *given = true;
                self.made += 1;
            }
            true
        }
    }
}

use base::Base;

/// Where a [`Copied`]'s host pages live: one contiguous virtual range, or one 4 KiB pointer per
/// chunk directly into non-contiguous guest RAM runs.
enum Home {
    /// One contiguous mapping starting at the first byte.
    Contiguous(NonNull<u8>),
    /// One 4 KiB (`CHUNK`) pointer per chunk directly into guest RAM.
    Scattered(Box<[NonNull<u8>]>),
}

impl Home {
    /// Pointer to the first byte of `chunk` (`chunk < len / CHUNK`).
    ///
    /// # Safety
    ///
    /// `chunk` lies within the copy's chunks (`chunk * CHUNK < len`).
    #[inline]
    unsafe fn chunk_ptr(&self, chunk: usize) -> *mut u8 {
        match self {
            // SAFETY: `chunk * CHUNK < len`, lying in the contiguous mapping.
            Home::Contiguous(first) => unsafe { first.as_ptr().add(chunk * CHUNK) },
            // SAFETY: `chunk < pages.len()`, checked at construction.
            Home::Scattered(pages) => unsafe { pages.get_unchecked(chunk).as_ptr() },
        }
    }
}

/// A copy of pages and its base (the module's docs).
pub struct Copied {
    /// The pages' host storage: contiguous or per-chunk scattered guest RAM pointers.
    home: Home,
    /// The copy's first byte.
    copy: NonNull<u8>,
    /// The base ([`Base`]); none for a copy of pages whose GPU writes are dropped, whose lock its
    /// writes of the pages' bytes take all the same.
    base: Mutex<Base>,
    /// What it does with the GPU's writes and the CPU's ([`Kind`]).
    kind: Kind,
    /// The bytes of the pages it copies.
    len: usize,
    /// The copy's memory, rt's Shared block taken for it alone ([`import`]), whose handle keeps
    /// it until the copy goes; `None` in the tests, whose memory is their own.
    block: Option<rt::Block>,
    /// What runs as the copy goes, after it stopped syncing ([`import`]'s `release`).
    release: Mutex<Option<NoCopyDeallocator>>,
    /// For [`Kind::Drops`]: whether a command buffer whose uses can write the copy was committed
    /// since the copy was last written whole with none in flight ([`Self::copy_drops`]).
    gpu_dirty: AtomicBool,
    /// For [`Kind::Drops`]: how many committed command buffers with a writing use are still in
    /// flight over this copy.
    writers_in_flight: AtomicUsize,
}

// SAFETY: the pointers are to the pages, which stay mapped until the copy's release runs, and to
// the copy's memory, the copy's own, which its `block` keeps; each is read and written only under
// the base's lock, or by rt through its block.
unsafe impl Send for Copied {}
// SAFETY: as for `Send`.
unsafe impl Sync for Copied {}

impl Drop for Copied {
    /// No longer live, then its release (the module's docs, "Released"); its block goes back to
    /// rt after, with its handle. No sync runs: each holds the copy.
    fn drop(&mut self) {
        if let Some(block) = &self.block {
            let mut copies = COPIES.lock();
            let ours = (copies.get(&block.id)).is_some_and(|e| std::ptr::eq(e.copy.as_ptr(), self));
            let gone = ours.then(|| copies.remove(&block.id)).flatten();
            drop(copies);
            if gone.is_some() {
                LIVE.fetch_sub(1, Ordering::Release);
                LIVE_BYTES[0].fetch_sub(block.len, Ordering::AcqRel);
                let made = self.base.get_mut().made();
                BASE_BYTES[0].fetch_sub((made * CHUNK).to_u64(), Ordering::AcqRel);
            }
        }
        let release = self.release.lock().take();
        if let Some(release) = release {
            release();
        }
    }
}

impl Copied {
    /// The block of rt's that holds the copy; `None` in the tests, whose memory is their own.
    pub(super) fn block(&self) -> Option<&rt::Block> {
        self.block.as_ref()
    }

    /// A read-only mapping whose underlying bytes the guest can still change.
    pub(super) fn rereads_pages(&self) -> bool {
        self.kind == Kind::Drops
    }

    /// The bytes its base holds, its chunks' ([`BASE_MOST_KIB_CODE`]).
    #[cfg(test)]
    fn base_bytes(&self) -> u64 {
        (self.base.lock().made() * CHUNK).to_u64()
    }

    /// A copy of the `len` bytes at `home` in the memory `block` holds where given, whose first
    /// byte is `copy` and which holds `cap` bytes, the copy's bytes past `len` zeros, and the
    /// memory of its base, with no chunk given its base yet ("The base"), of `kind` (one whose GPU
    /// writes are dropped with no base), counted by no why; `None` where `len` is 0, no whole
    /// number of chunks or past `cap`, or where the process has no memory for the base.
    ///
    /// # Safety
    ///
    /// The `len` bytes at `home` are mapped readable until the copy goes, and writable too unless
    /// `kind` drops the GPU's writes; the `cap` bytes at `copy`, 8-aligned, are memory of the
    /// copy's alone, mapped readable and writable until the copy goes.
    unsafe fn new(
        home: NonNull<u8>,
        len: usize,
        kind: Kind,
        (copy, cap, block): (NonNull<u8>, usize, Option<rt::Block>),
    ) -> Option<Copied> {
        // SAFETY: the caller's.
        unsafe { Self::new_home(Home::Contiguous(home), len, kind, (copy, cap, block)) }
    }

    /// [`Self::new`] over either a contiguous mapping or per-chunk scattered guest RAM pointers.
    ///
    /// # Safety
    ///
    /// Every chunk in `home` is mapped readable until the copy goes, and writable unless `kind`
    /// drops the GPU's writes; the `cap` bytes at `copy`, 8-aligned, are memory of the copy's
    /// alone, mapped readable and writable until the copy goes.
    unsafe fn new_home(
        home: Home,
        len: usize,
        kind: Kind,
        (copy, cap, block): (NonNull<u8>, usize, Option<rt::Block>),
    ) -> Option<Copied> {
        if len == 0 || !len.is_multiple_of(CHUNK) || len > cap {
            return None;
        }
        let total_chunks = len / CHUNK;
        if let Home::Scattered(pages) = &home
            && pages.len() != total_chunks
        {
            return None;
        }
        let chunks = match kind {
            Kind::Drops | Kind::Unchanging { .. } => 0,
            Kind::Merges => total_chunks,
        };
        let base = Base::new(chunks)?;
        // SAFETY: the pages' `len` bytes are readable, and the copy's `cap` bytes memory of the
        // copy's own (the caller's).
        unsafe {
            match &home {
                Home::Contiguous(first) => {
                    std::ptr::copy_nonoverlapping(first.as_ptr(), copy.as_ptr(), len);
                }
                Home::Scattered(pages) => {
                    for (chunk, &page) in pages.iter().enumerate() {
                        std::ptr::copy_nonoverlapping(
                            page.as_ptr(),
                            copy.as_ptr().add(chunk * CHUNK),
                            CHUNK,
                        );
                    }
                }
            }
            copy.as_ptr().add(len).write_bytes(0, cap - len);
        }
        Some(Copied {
            home,
            copy,
            base: Mutex::new(base),
            kind,
            len,
            block,
            release: Mutex::new(None),
            gpu_dirty: AtomicBool::new(false),
            writers_in_flight: AtomicUsize::new(0),
        })
    }

    /// Writes into the copy the bytes of the pages that differ from the base in `chunks`, by
    /// rising chunk, the copy standing for a chunk's base where it has none, and the base takes
    /// them; and gives each chunk of the use's `writes`, where a use can write the copy, which
    /// `chunks` hold, its base where it has none: the pages' bytes its compare read, which the
    /// copy holds from then, never the pages read again, which the guest may have written since
    /// ("The base"); counted where the copy has a block ([`BASE_MOST_KIB_CODE`]). The bytes
    /// written and the bytes gone through. Into a copy of pages whose GPU writes are dropped, the
    /// chunks, or the whole of the pages where a use can write it ([`Self::copy_drops`]); nothing
    /// into one of unchanging pages ("Unchanging pages"). The base of a use that can write it has
    /// its memory ([`Self::room`]).
    fn copy_in_use(
        &self,
        chunks: impl Iterator<Item = Range<usize>>,
        writes: Option<(&Ranges, Room)>,
    ) -> (u64, u64) {
        match self.kind {
            Kind::Merges => {}
            Kind::Drops => return self.copy_drops(chunks, writes.is_some()),
            Kind::Unchanging { .. } => return (0, 0),
        }
        let mut base = self.base.lock();
        let none = Ranges::EMPTY;
        let mut writes = writes.map(|(set, Room(()))| set.chunks(&none, self.len).peekable());
        let mut now = [0_u64; WORDS];
        let (mut written, mut scanned, mut made) = (0_u64, 0_u64, 0_usize);
        for chunk in chunks.flatten() {
            scanned += CHUNK.to_u64();
            let at = chunk * CHUNK;
            // Snapshot `home` once into our local stack buffer so every comparison and store below
            // operates on immutable local bytes with zero concurrent writers. This avoids the
            // second 4 KiB stack copy (`agreed`) when a chunk has no base (>96% of live bytes) and
            // lets `first_diff_block` compare memory no one writes meanwhile.
            // SAFETY: the chunk lies in the pages, mapped until the copy goes (`new`'s contract).
            unsafe { read_chunk(self.home.chunk_ptr(chunk), &mut now) };
            let given = base.is_given(chunk);
            let need_base = !given && writes.as_mut().is_some_and(|runs| reaches(runs, chunk));
            if let Some(was) = base.of(chunk) {
                let mut from = 0;
                // SAFETY: `now` and `was` are `CHUNK` bytes each, 8-aligned, written by no one else.
                while let Some(block) =
                    unsafe { first_diff_block(now.as_ptr().cast(), was.as_ptr().cast(), from) }
                {
                    from = block + BLOCK;
                    let words = now.iter().zip(was.iter_mut()).enumerate();
                    for (i, (word, was)) in words.skip(block / 8).take(BLOCK / 8) {
                        if word != was {
                            // SAFETY: the word lies in the copy's first bytes, 8-aligned.
                            let to = unsafe { self.copy.as_ptr().add(at + 8 * i) };
                            // SAFETY: as above.
                            written += unsafe { store(to, *word, *was, None) };
                            *was = *word;
                        }
                    }
                }
            } else {
                // SAFETY: `copy_at` lies in the copy's first bytes, 8-aligned.
                let copy_at = unsafe { self.copy.as_ptr().add(at) };
                let mut from = 0;
                // SAFETY: `now` is `CHUNK` bytes, 8-aligned, and so is the chunk at `copy_at`, which
                // no one writes meanwhile: a use that can write it gives it its base first, under
                // the lock held here ("The base").
                while let Some(block) =
                    unsafe { first_diff_block(now.as_ptr().cast(), copy_at, from) }
                {
                    from = block + BLOCK;
                    for (i, &word) in now.iter().enumerate().skip(block / 8).take(BLOCK / 8) {
                        // SAFETY: `8 * i` lies within the chunk in `self.copy`, 8-aligned.
                        let to = unsafe { copy_at.add(8 * i).cast::<u64>() };
                        // SAFETY: as above.
                        let was = unsafe { to.read() };
                        if word != was {
                            // The whole word, as the copy holds no byte of the GPU's to keep here.
                            // SAFETY: as above.
                            unsafe { to.write(word) };
                            written += changed_bytes(word ^ was);
                        }
                    }
                }
                if need_base {
                    #[cfg(test)]
                    BEFORE_GIVE.with_borrow_mut(|hook| {
                        if let Some(hook) = hook {
                            hook(chunk);
                        }
                    });
                    made += usize::from(base.give(chunk, &now));
                }
            }
        }
        if made > 0 && self.block.is_some() {
            gauge_rose(&BASE_BYTES, BASE_MOST_KIB_CODE, (made * CHUNK).to_u64());
        }
        (written, scanned)
    }

    /// The memory of its base, taken now where it has none yet ("The base"); [`NoBase`] where the
    /// process has none. A copy whose GPU writes are dropped needs none.
    fn room(&self) -> Result<Room, NoBase> {
        match self.base.lock().room() {
            true => Ok(Room(())),
            false => Err(NoBase::of(self.len)),
        }
    }

    /// Syncs a read-only use of `self` over `chunks`.
    fn copy_in(&self, chunks: impl Iterator<Item = Range<usize>>) -> (u64, u64) {
        self.copy_in_use(chunks, None)
    }

    /// Writes the pages into a copy of them whose GPU writes are dropped ("Writes dropped"), for
    /// uses that reach `chunks` and can write it where `writes`: the whole of the pages where they
    /// can write it, where a command buffer whose uses can write it is in flight
    /// (`writers_in_flight`), or where one was committed since the last whole write made with none
    /// in flight (`gpu_dirty`); else each chunk of `chunks` as it is, with no compare. The bytes
    /// written, twice.
    fn copy_drops(&self, chunks: impl Iterator<Item = Range<usize>>, writes: bool) -> (u64, u64) {
        let _held = self.base.lock();
        if writes {
            self.gpu_dirty.store(true, Ordering::Release);
            let len = self.copy_whole_locked();
            return (len, len);
        }
        let dirty = self.gpu_dirty.swap(false, Ordering::AcqRel);
        if dirty || self.writers_in_flight.load(Ordering::Acquire) > 0 {
            let len = self.copy_whole_locked();
            if self.writers_in_flight.load(Ordering::Acquire) > 0 {
                self.gpu_dirty.store(true, Ordering::Release);
            }
            return (len, len);
        }
        let mut written = 0_u64;
        for run in chunks {
            let (at, past) = (run.start * CHUNK, (run.end * CHUNK).min(self.len));
            if at >= past {
                continue;
            }
            // SAFETY: the run's bytes lie in the pages, readable until the copy goes, and in the
            // copy's first `len` bytes, its own (`new`'s contract); a raw copy, as memory others
            // write at any time is read.
            unsafe {
                match &self.home {
                    Home::Contiguous(first) => {
                        std::ptr::copy_nonoverlapping(
                            first.as_ptr().add(at),
                            self.copy.as_ptr().add(at),
                            past - at,
                        );
                    }
                    Home::Scattered(pages) => {
                        let end_chunk = past / CHUNK;
                        for chunk in run.start..end_chunk {
                            std::ptr::copy_nonoverlapping(
                                pages.get_unchecked(chunk).as_ptr(),
                                self.copy.as_ptr().add(chunk * CHUNK),
                                CHUNK,
                            );
                        }
                    }
                }
            }
            written += (past - at).to_u64();
        }
        (written, written)
    }

    /// Writes into the pages the bytes of the copy that differ from the base where the pages'
    /// still are the base's, and the base takes the copy's: the bytes written and the bytes gone
    /// through. A chunk with no base, which a use that can write it gives one at its commit, is
    /// left as it is ("The base").
    fn merge_back(&self, chunks: impl Iterator<Item = Range<usize>>) -> (u64, u64) {
        let mut base = self.base.lock();
        let mut written = 0;
        let mut scanned = 0;
        for chunk in chunks.flatten() {
            let Some(was) = base.of(chunk) else {
                continue;
            };
            scanned += CHUNK.to_u64();
            let at = chunk * CHUNK;
            // Fast path: scan `copy` against `was` in 64-byte blocks, so a block that agrees skips
            // `read_word` and `home` entirely with no 4 KiB stack copy.
            // SAFETY: `at` lies in `self.copy`, 8-byte aligned and readable (`new`'s contract).
            let copy_at = unsafe { self.copy.as_ptr().add(at) };
            let mut from = 0;
            // SAFETY: `copy_at` is the chunk's `CHUNK` bytes in the copy, 8-aligned and readable
            // until the copy goes (`new`'s contract), and `was` its base, which no one else
            // writes while the base's lock is held. The copy is not quiescent here: work still in
            // flight that can write it, another command buffer's, and a CPU write through rt
            // (`before_cpu_write`), which takes no lock of the copy's, may write it as the scan
            // reads it. The scan answers only which 64-byte blocks differ, and each word in a
            // differing block is read again with `read_word`: a word no one writes meanwhile reads
            // the same in both, and a word a write races that the scan misses stays in the copy
            // unlike its base, so a later merge back of the chunk, at the completion of the work
            // that wrote it or of the next that can write it, writes it into the pages, as it
            // would a write that landed just after this merge.
            while let Some(block) = unsafe { first_diff_block(copy_at, was.as_ptr().cast(), from) }
            {
                from = block + BLOCK;
                for (i, was) in was.iter_mut().enumerate().skip(block / 8).take(BLOCK / 8) {
                    // SAFETY: `8 * i` lies within the chunk in `self.copy`.
                    let gpu = unsafe { read_word(copy_at.add(8 * i)) };
                    if gpu != *was {
                        // SAFETY: `8 * i` lies in `chunk`'s home page, 8-byte aligned and writable.
                        let to = unsafe { self.home.chunk_ptr(chunk).add(8 * i) };
                        // SAFETY: as above.
                        let cpu = unsafe { read_word(to) };
                        // SAFETY: as above.
                        written += unsafe { store(to, gpu, *was, Some(cpu)) };
                        *was = gpu;
                    }
                }
            }
        }
        (written, scanned)
    }

    /// Writes the whole of the pages into the copy again, the GPU's writes to it put back ("Writes
    /// dropped", "Unchanging pages"); the pages are never written: the bytes written.
    fn copy_whole(&self) -> u64 {
        let _held = self.base.lock();
        self.copy_whole_locked()
    }

    /// [`Self::copy_whole`] with [`Self::base`] already locked.
    fn copy_whole_locked(&self) -> u64 {
        // SAFETY: the pages' `len` bytes are readable until the copy goes (`new`'s contract), and
        // the copy's first `len` bytes its own; a raw copy, as memory others write at any time is
        // read.
        unsafe {
            match &self.home {
                Home::Contiguous(first) => {
                    std::ptr::copy_nonoverlapping(first.as_ptr(), self.copy.as_ptr(), self.len);
                }
                Home::Scattered(pages) => {
                    for (chunk, &page) in pages.iter().enumerate() {
                        std::ptr::copy_nonoverlapping(
                            page.as_ptr(),
                            self.copy.as_ptr().add(chunk * CHUNK),
                            CHUNK,
                        );
                    }
                }
            }
        }
        self.len.to_u64()
    }
}

/// The bytes of its copy a texture over a buffer lies over, as the buffer's offset in the copy's
/// block and the range of the buffer's bytes from it, of `over`, the buffer's offset, its length
/// and the bytes of it the texture lies over (`RtTexture::over`): those bytes, or every byte of
/// the buffer where the texture is rt's texture over both planes of a surface (`two_plane`),
/// whose bytes `over` names plane 0's of, or where it lies over none of them. `None` where it
/// lies over no buffer that lives, whose use reaches the whole of the copy.
fn texture_span(over: Option<(u64, u64, &Range<u64>)>, two_plane: bool) -> Option<Span> {
    let (buf_offset, buf_len, range) = over?;
    let span = if two_plane || range.is_empty() {
        0..buf_len
    } else {
        range.clone()
    };
    Some((buf_offset, span))
}

/// Reads one 8-byte aligned word from memory that another thread may write concurrently, with
/// relaxed ordering (a single plain load instruction on arm64/x86_64, no fence).
///
/// # Safety
///
/// `from` is 8-byte aligned and points to 8 readable bytes.
#[inline]
unsafe fn read_word(from: *const u8) -> u64 {
    // SAFETY: the caller guarantees `from` is 8-byte aligned and readable.
    unsafe {
        std::sync::atomic::AtomicU64::from_ptr(from.cast::<u64>().cast_mut())
            .load(Ordering::Relaxed)
    }
}

/// Whether the 64 bytes ([`BLOCK`]) at `a` and at `b` agree, by plain `u64` loads with no branch
/// between them, which LLVM compiles to vector compares on x86-64 and arm64. Written by hand in
/// NEON it was no faster on an M3 Max; written with iterators (`step_by`, `fold`) it was slower
/// than the scan of 32-byte blocks before it, there and on a Ryzen 7 7840HS.
///
/// # Safety
///
/// `a` and `b` are 8-byte aligned and each points to `BLOCK` readable bytes.
#[inline]
unsafe fn block_agrees(a: *const u8, b: *const u8) -> bool {
    let mut differ = 0_u64;
    for i in 0..BLOCK / 8 {
        // SAFETY: the caller's; word `i` lies in the block.
        unsafe {
            differ |= a.add(8 * i).cast::<u64>().read() ^ b.add(8 * i).cast::<u64>().read();
        }
    }
    differ == 0
}

/// The first 64-byte block ([`BLOCK`]), by its first byte, from the block at `from` on, in which
/// the chunks at `a` and `b` differ; `None` where they agree from there on. A commit's copy in
/// passes memory no one else writes as it reads it: a local snapshot of the pages, the base under
/// its lock, or a chunk of the copy with no base, which no work has written ("The base"). A
/// completion's merge back passes a chunk of the copy that work still in flight and rt's CPU writes
/// may write as it reads it (`Copied::merge_back`), where the answer only says which block's words
/// are compared, each read again.
///
/// # Safety
///
/// `a` and `b` are 8-byte aligned and each points to `CHUNK` readable bytes. Where either may be
/// written while this runs, the answer may miss a word being written: the caller reads each word of
/// the block again, and leaves a word it missed to a later compare.
#[inline]
unsafe fn first_diff_block(a: *const u8, b: *const u8, mut from: usize) -> Option<usize> {
    const { assert!(CHUNK.is_multiple_of(BLOCK) && BLOCK.is_multiple_of(8)) };
    debug_assert!(from.is_multiple_of(BLOCK));
    while from < CHUNK {
        // SAFETY: the block at `from` lies in the chunk at each.
        if !unsafe { block_agrees(a.add(from), b.add(from)) } {
            return Some(from);
        }
        from += BLOCK;
    }
    None
}

/// The chunk at `from` read into `into` with a raw copy, as memory others write at any time is
/// read.
///
/// # Safety
///
/// `from` is `CHUNK` readable bytes.
unsafe fn read_chunk(from: *const u8, into: &mut [u64; WORDS]) {
    // SAFETY: the caller's, and `into` is `CHUNK` bytes of the caller's own.
    unsafe { std::ptr::copy_nonoverlapping(from, into.as_mut_ptr().cast::<u8>(), CHUNK) };
}

/// Whether `chunk` lies in one of `runs`, runs of chunks by start, no two overlapping, asked of
/// chunks in rising order: the runs that end before it are passed for good.
fn reaches(runs: &mut Peekable<impl Iterator<Item = Range<usize>>>, chunk: usize) -> bool {
    while runs.next_if(|run| run.end <= chunk).is_some() {}
    runs.peek().is_some_and(|run| run.start <= chunk)
}

#[cfg(test)]
thread_local! {
    /// Whether this thread's bases find the process with no memory for them (the tests').
    pub(super) static NO_MEMORY: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// What the tests call with each chunk a sync gives its base (`BEFORE_GIVE`).
#[cfg(test)]
type GiveHook = Box<dyn FnMut(usize)>;

#[cfg(test)]
thread_local! {
    /// Called in the tests with each chunk a sync gives its base, after the chunk's compare and
    /// before the give: a write of the guest's into the pages between the two
    /// (`a_guest_write_between_compare_and_give_reaches_the_copy_next`).
    static BEFORE_GIVE: std::cell::RefCell<Option<GiveHook>> =
        const { std::cell::RefCell::new(None) };
}

/// How many of `differ`'s bytes are not 0: the bytes in which two words differ, of their
/// exclusive or.
#[inline]
fn changed_bytes(differ: u64) -> u64 {
    // Each byte's bits joined into its lowest; the bits that cross into a byte from the next one
    // up land above the ones joined.
    let joined = differ | (differ >> 4);
    let joined = joined | (joined >> 2);
    let joined = joined | (joined >> 1);
    u64::from((joined & 0x0101_0101_0101_0101).count_ones())
}

/// Writes into the 8 bytes at `to` each byte of `new` that differs from `was`'s, and where `other`
/// is given only those whose byte of `other` still is `was`'s: in one store where all 8 are, else
/// byte by byte. The bytes written.
///
/// # Safety
///
/// `to` is 8 writable bytes, 8-aligned.
#[inline]
unsafe fn store(to: *mut u8, new: u64, was: u64, other: Option<u64>) -> u64 {
    let differ = new ^ was;
    if differ == 0 {
        return 0;
    }
    // Whether no byte of `differ` is 0: a byte's lower 7 bits and 0x7f carry into its highest where
    // one of them is set, and never past it.
    let every_byte = (((differ & 0x7f7f_7f7f_7f7f_7f7f).wrapping_add(0x7f7f_7f7f_7f7f_7f7f)
        | differ)
        & 0x8080_8080_8080_8080)
        == 0x8080_8080_8080_8080;
    if every_byte && other.is_none_or(|o| o == was) {
        // SAFETY: the caller's.
        unsafe { to.cast::<u64>().write(new) };
        return 8;
    }
    let (n, w) = (new.to_ne_bytes(), was.to_ne_bytes());
    let o = other.map(u64::to_ne_bytes);
    let mut written = 0;
    for j in 0..8 {
        if n[j] != w[j] && o.is_none_or(|o| o[j] == w[j]) {
            // SAFETY: the caller's; `j` is below 8.
            unsafe { to.add(j).write(n[j]) };
            written += 1;
        }
    }
    written
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::answer::counted;

    /// `n` chunks of the process's own memory, 8-aligned.
    fn chunks(n: usize) -> Box<[u64]> {
        vec![0_u64; n * WORDS].into_boxed_slice()
    }

    /// The bytes at `at`, `len` of them.
    fn bytes(at: NonNull<u8>, len: usize) -> Vec<u8> {
        // SAFETY: the callers' pointers are a copy's or the test's pages, at least `len` long.
        unsafe { std::slice::from_raw_parts(at.as_ptr(), len) }.to_vec()
    }

    /// The bytes past the copy's first `len` in its memory, as [`copy_of`] makes it.
    const TAIL: usize = 64;

    /// A copy of the `len` bytes at `home` in memory of the test's own, never freed, [`TAIL`]
    /// bytes of 0xee past them, of `kind` (`Copied::new`).
    ///
    /// # Safety
    ///
    /// As `Copied::new`'s for `home`.
    unsafe fn copy_of(home: NonNull<u8>, len: usize, kind: Kind) -> Option<Copied> {
        let memory = vec![0xeeee_eeee_eeee_eeee_u64; (len + TAIL) / 8].leak();
        let cap = memory.len() * 8;
        let copy = NonNull::new(memory.as_mut_ptr().cast::<u8>()).expect("the memory");
        // SAFETY: the caller's for `home`; the memory is the copy's alone, never freed, 8-aligned.
        unsafe { Copied::new(home, len, kind, (copy, cap, None)) }
    }

    /// An absent span stays absent on a second reference. A distinct
    /// texture with equal contents still has its own place in the list.
    #[test]
    fn tiled_reads_keep_the_first_span_and_visit_distinct_tiles_in_order() {
        let first = Arc::new(0);
        let second = Arc::new(0);
        let mut reads = TileReads::default();
        reads.note(&first, || None);
        reads.note(&first, || panic!("repeat took another span"));
        assert!(matches!(reads, TileReads::One(_)));
        reads.note(&second, || Some((8, 0..4)));
        reads.note(&first, || panic!("repeat after spill"));
        reads.note(&second, || panic!("repeat of second tile"));
        let entries: Vec<_> = std::mem::take(&mut reads).into_reads().collect();
        assert_eq!(entries.len(), 2);
        assert!(Arc::ptr_eq(&entries[0].0, &first));
        assert_eq!(entries[0].1, None);
        assert!(Arc::ptr_eq(&entries[1].0, &second));
        assert_eq!(entries[1].1, Some((8, 0..4)));
        drop(entries);
        assert_eq!(Arc::strong_count(&first), 1);
        assert_eq!(Arc::strong_count(&second), 1);
        assert_eq!(std::mem::take(&mut reads).into_reads().count(), 0);
        reads.note(&first, || Some((4, 4..8)));
        assert_eq!(
            reads.into_reads().collect::<Vec<_>>(),
            [(first, Some((4, 4..8)))]
        );
    }

    /// 96 rows of 15 RGBA8 texels at a pitch of 64 take two chunks. The table
    /// would overflow counting the rows by their bytes, syncing all 64 chunks.
    #[test]
    fn padded_rows_sync_only_their_chunks() -> Result<(), &'static str> {
        let len = 64 * CHUNK;
        let mut pages = chunks(len / CHUNK);
        let home = NonNull::new(pages.as_mut_ptr().cast::<u8>()).ok_or("pages")?;
        // SAFETY: the pages outlive the copy.
        let copied = Arc::new(unsafe { copy_of(home, len, Kind::Merges) }.ok_or("copy")?);
        let used = Used::default();
        let rows = || (0..96_u64).map(|row| row * 64..row * 64 + 60);
        let at = (2 * CHUNK + 32).to_u64();
        used.add_ranges(&copied, true, at, rows());
        let uses = used.take();
        let sync = |u: &CopyUse| {
            let scanned = copied
                .copy_in_use(
                    u.reads.chunks(&u.writes, len),
                    Some((&u.writes, copied.room().expect("memory"))),
                )
                .1;
            let back = copied.merge_back(u.writes.chunks(&Ranges::EMPTY, len)).1;
            (scanned / CHUNK.to_u64(), back / CHUNK.to_u64())
        };
        assert_eq!(sync(&uses[0]), (2, 2));

        // A write straddling a boundary leaves a read-only chunk and an untouched
        // one between it and the rows. Record the writes in reverse order too.
        let end = (7 * CHUNK).to_u64();
        used.add_ranges(&copied, true, 0, std::iter::once(end - 1..end + 1));
        used.add_ranges(&copied, true, at, rows().rev());
        used.add_ranges(&copied, false, (4 * CHUNK).to_u64(), std::iter::once(0..1));
        let uses = used.take();
        assert_eq!(sync(&uses[0]), (5, 4));
        assert_eq!(
            uses[0]
                .writes
                .chunks(&Ranges::EMPTY, len)
                .collect::<Vec<_>>(),
            [2..4, 6..8]
        );
        Ok(())
    }

    /// Ordinary reads and writes keep their original footprint. A row start outside
    /// the compact representation, on promotion or on append, cannot wrap around.
    #[test]
    fn strided_reads_fit_the_original_table_and_decline_large_offsets() {
        assert_eq!(size_of::<Ranges>(), size_of::<Option<Vec<Range<usize>>>>());
        let pitch = 4 * CHUNK;
        let limit = u32::MAX.to_usize() + 1;
        for rows_to_limit in [MAX_RANGES, MAX_RANGES + 1] {
            let mut ranges = Ranges::EMPTY;
            let first = limit - rows_to_limit * pitch;
            for i in 0..rows_to_limit {
                let at = first + i * pitch;
                ranges.add_read_only(at..at + 256);
            }
            assert_ne!(ranges, Ranges::All);
            ranges.add_read_only(limit..limit + 256);
            assert_eq!(ranges, Ranges::All);
        }
    }

    /// A 17th sparse row no longer expands a read of a dropping copy to the entire block.
    /// Chunk rounding follows the true pitch and buffer offset. A byte in a gap is copied
    /// when a subsequent command buffer reads that gap. Writers still require a full restore.
    #[test]
    fn strided_dropping_reads_keep_rows_and_put_back_whole_after_a_write()
    -> Result<(), &'static str> {
        let n = 270;
        let mut pages = chunks(n);
        let len = n * CHUNK;
        let home = NonNull::new(pages.as_mut_ptr().cast::<u8>()).ok_or("pages")?;
        // SAFETY: the pages outlive the copy.
        let copied = Arc::new(unsafe { copy_of(home, len, Kind::Drops) }.ok_or("copy")?);
        let used = Used::default();
        let rows = |height: usize, pitch: usize| {
            (0..height).map(move |i| (i * pitch).to_u64()..(i * pitch + 512).to_u64())
        };
        let at = CHUNK - 256;
        for height in [16, 17, 64] {
            for pitch in [4 * CHUNK, 4 * CHUNK - 1024] {
                used.add_ranges(&copied, false, at.to_u64(), rows(height, pitch));
                let uses = used.take();
                assert_eq!(
                    matches!(uses[0].reads, Ranges::Rows(_)),
                    height > MAX_RANGES
                );
                let actual: Vec<_> = uses[0]
                    .reads
                    .chunks(&uses[0].writes, len)
                    .flatten()
                    .collect();
                let expected: Vec<_> = (0..height)
                    .flat_map(|i| {
                        let first = at + i * pitch;
                        first / CHUNK..(first + 512).div_ceil(CHUNK)
                    })
                    .collect();
                assert_eq!(actual, expected);
            }
        }
        // SAFETY: a word in a gap and one on the far side of the last row's boundary.
        let gap = 2 * CHUNK + 32;
        let last = 253 * CHUNK + 17;
        unsafe {
            home.as_ptr().add(gap).write(11);
            home.as_ptr().add(last).write(22);
        }
        used.add_ranges(&copied, false, at.to_u64(), rows(64, 4 * CHUNK));
        copy_in(&used.take()).map_err(|_| "read")?;
        let staged = bytes(copied.copy, len);
        assert_eq!((staged[gap], staged[last]), (0, 22));
        used.add_ranges(&copied, false, gap.to_u64(), rows(17, 4 * CHUNK));
        copy_in(&used.take()).map_err(|_| "second read")?;
        assert_eq!(bytes(copied.copy, len)[gap], 11);
        used.add_ranges(&copied, false, 0, rows(17, 4 * CHUNK));
        used.add_ranges(&copied, true, 0, std::iter::once(0..1));
        let uses = used.take();
        let flight = InFlightDrops::new(&uses);
        copy_in(&uses).map_err(|_| "write")?;
        // SAFETY: simulate a GPU write outside the next read.
        unsafe { copied.copy.as_ptr().add(gap).write(99) };
        drop(flight);
        used.add_ranges(&copied, false, 0, rows(17, 4 * CHUNK));
        copy_in(&used.take()).map_err(|_| "restore")?;
        assert_eq!(bytes(copied.copy, len)[gap], 11);
        assert_eq!(bytes(home, len)[gap], 11);
        Ok(())
    }

    /// An irregular row or another use outside the series conservatively takes the whole
    /// copy. Neither writes nor copies that merge GPU writes adopt a series.
    #[test]
    fn strided_reads_keep_the_fallback_for_aliases_and_writable_pages() -> Result<(), &'static str>
    {
        let mut pages = chunks(128);
        let home = NonNull::new(pages.as_mut_ptr().cast::<u8>()).ok_or("pages")?;
        let len = 128 * CHUNK;
        let rows = || {
            (0..=MAX_RANGES).map(|i| {
                let at = (4 * i * CHUNK).to_u64();
                at..at + 256
            })
        };
        let used = Used::default();
        for (kind, writes) in [
            (Kind::Drops, false),
            (Kind::Drops, true),
            (Kind::Merges, false),
        ] {
            // SAFETY: the pages outlive every copy.
            let copied = Arc::new(unsafe { copy_of(home, len, kind) }.ok_or("copy")?);
            used.add_ranges(&copied, writes, 0, rows());
            let uses = used.take();
            let ranges = if writes {
                &uses[0].writes
            } else {
                &uses[0].reads
            };
            if writes || kind == Kind::Merges {
                assert_eq!(*ranges, Ranges::All);
                continue;
            }
            assert!(matches!(ranges, Ranges::Rows(_)));
            let mut irregular = ranges.clone();
            irregular.add_read_only(1..2);
            assert_eq!(irregular, Ranges::All);
            let mut other = Ranges::EMPTY;
            other.add(3 * CHUNK..4 * CHUNK);
            assert_eq!(ranges.chunks(&other, len).flatten().count(), len / CHUNK);
            used.add_ranges(&copied, false, 0, rows());
            used.add(Some(&copied), false);
            assert_eq!(used.take()[0].reads, Ranges::All);
        }
        Ok(())
    }

    /// A refused commit puts a Managed buffer's ranges back alongside a newer
    /// name. Keep both at the buffer's offset, with no second rounding.
    #[test]
    fn pending_chunks_survive_a_refused_commit() -> Result<(), &'static str> {
        let mut pages = chunks(8);
        let home = NonNull::new(pages.as_mut_ptr().cast::<u8>()).ok_or("pages")?;
        // SAFETY: the pages outlive the copy.
        let copied = Arc::new(unsafe { copy_of(home, 8 * CHUNK, Kind::Merges) }.ok_or("copy")?);
        let pending = Arc::new(Pending::new(
            &copied,
            (2 * CHUNK + 32).to_u64(),
            (5 * CHUNK).to_u64(),
        ));
        for i in 0..=MAX_RANGES.to_u64() {
            pending.name(2 * i..2 * i + 1);
        }
        let used = Used::default();
        used.note_named(&copied, &pending);
        let mut uses = used.take();
        let taken = take_named(&mut uses);
        let at = (3 * CHUNK - 32).to_u64();
        pending.name(at - 1..at + 1);
        taken.give_back();
        used.note_named(&copied, &pending);
        let mut retry = used.take();
        drop(take_named(&mut retry));
        assert_eq!(
            retry[0]
                .reads
                .chunks(&Ranges::EMPTY, 8 * CHUNK)
                .collect::<Vec<_>>(),
            [2..3, 4..6]
        );
        assert!(pending.take().is_empty());
        Ok(())
    }

    #[test]
    fn blit_ranges_coalesce_clamp_and_fall_back_independently() -> Result<(), &'static str> {
        let count = 2 * MAX_RANGES + 1;
        let mut pages = chunks(count);
        let home = NonNull::new(pages.as_mut_ptr().cast::<u8>()).ok_or("pages")?;
        let len = count * CHUNK;
        // SAFETY: the pages outlive the copy.
        let copied = Arc::new(unsafe { copy_of(home, len, Kind::Merges) }.ok_or("copy")?);
        let used = Used::default();
        let end = len.to_u64();
        used.add_ranges(&copied, false, 10, [3..3, end..u64::MAX]);
        assert!(used.take().is_empty());
        used.add_ranges(
            &copied,
            false,
            10,
            [12..20, 0..7, 6..12, end - 11..u64::MAX],
        );
        used.add_ranges(&copied, true, 0, std::iter::once(1..2));
        let uses = used.take();
        assert_eq!(uses[0].reads, Ranges::Known(vec![10..30, len - 1..len]));
        assert_eq!(
            uses[0]
                .reads
                .chunks(&uses[0].writes, len)
                .collect::<Vec<_>>(),
            [0..1, count - 1..count],
        );
        // With one whole untouched chunk between writes, the last one exceeds the limit.
        used.add_ranges(
            &copied,
            true,
            0,
            (0..=MAX_RANGES.to_u64()).map(|n| {
                let at = 2 * n * CHUNK.to_u64();
                at..at + 1
            }),
        );
        used.add_ranges(&copied, false, 0, std::iter::once(2..3));
        let uses = used.take();
        assert_eq!(uses[0].writes, Ranges::All);
        assert_eq!(
            uses[0].reads,
            Ranges::Known(std::iter::once(2..3).collect())
        );
        Ok(())
    }

    #[test]
    fn a_full_shader_use_expands_a_local_blit_use() -> Result<(), &'static str> {
        let mut pages = chunks(2);
        let home = NonNull::new(pages.as_mut_ptr().cast::<u8>()).ok_or("pages")?;
        // SAFETY: the pages outlive the copy.
        let copied = Arc::new(unsafe { copy_of(home, 2 * CHUNK, Kind::Merges) }.ok_or("copy")?);
        let used = Used::default();
        for shader_writes in [false, true] {
            used.add_ranges(&copied, true, 0, std::iter::once(5..8));
            used.add(Some(&copied), shader_writes);
            let uses = used.take();
            assert_eq!(uses.len(), 1);
            assert_eq!(uses[0].reads, Ranges::All);
            let expected = if shader_writes {
                Ranges::All
            } else {
                Ranges::Known(std::iter::once(5..8).collect())
            };
            assert_eq!(uses[0].writes, expected);
        }
        Ok(())
    }

    #[test]
    fn local_blit_syncs_only_its_chunks_and_keeps_cpu_writes() -> Result<(), &'static str> {
        let mut pages = chunks(5);
        let home = NonNull::new(pages.as_mut_ptr().cast::<u8>()).ok_or("pages")?;
        let len = 5 * CHUNK;
        // SAFETY: the pages outlive the copy.
        let copied = Arc::new(unsafe { copy_of(home, len, Kind::Merges) }.ok_or("copy")?);
        let used = Used::default();
        let (read, write, outside) = (CHUNK, 2 * CHUNK + 8, 4 * CHUNK);
        used.add_ranges(
            &copied,
            false,
            read.to_u64(),
            std::iter::once(0..CHUNK.to_u64()),
        );
        used.add_ranges(
            &copied,
            true,
            write.to_u64(),
            std::iter::once(0..CHUNK.to_u64()),
        );
        let uses = used.take();
        // SAFETY: each byte range lies inside its respective allocation.
        unsafe {
            home.as_ptr().add(read).write_bytes(0x11, CHUNK);
            home.as_ptr().add(write).write_bytes(0x22, CHUNK);
            home.as_ptr().add(outside).write(0x33);
        }
        copy_in(&uses).expect("bases");
        // SAFETY: same bounds as above, including the eight bytes before the destination.
        unsafe {
            assert_eq!(bytes(copied.copy.add(read), CHUNK), [0x11; CHUNK]);
            assert_eq!(bytes(copied.copy.add(write), CHUNK), [0x22; CHUNK]);
            assert_eq!(copied.copy.as_ptr().add(outside).read(), 0);
            copied.copy.as_ptr().add(write).write_bytes(0x44, CHUNK);
            home.as_ptr().add(write).write(0x55);
            home.as_ptr().add(write - 1).write(0x66);
            copied.copy.as_ptr().add(outside + 1).write(0x77);
        }
        merge_back(&uses, false);
        // SAFETY: same bounds as above.
        unsafe {
            assert_eq!(bytes(home.add(write - 1), 2), [0x66, 0x55]);
            assert_eq!(bytes(home.add(write + 1), CHUNK - 1), [0x44; CHUNK - 1]);
            assert_eq!(bytes(home.add(outside), 2), [0x33, 0]);
        }
        Ok(())
    }

    /// A sync of a 4 KiB blit's range goes through the chunks the range reaches alone: one where
    /// it starts at a chunk, two where it straddles one, where a whole sync goes through all of
    /// the copy's, in the copy in of a use that can write them and in the merge back.
    #[test]
    fn a_4_kib_blit_s_sync_goes_through_only_the_chunks_it_reaches() -> Result<(), &'static str> {
        let len = 64 * CHUNK;
        let mut pages = chunks(len / CHUNK);
        let home = NonNull::new(pages.as_mut_ptr().cast::<u8>()).ok_or("pages")?;
        // SAFETY: the pages outlive the copy.
        let copied = Arc::new(unsafe { copy_of(home, len, Kind::Merges) }.ok_or("copy")?);
        for (offset, reached) in [(len / 2, 1), (len / 2 + 4, 2)] {
            let used = Used::default();
            used.add_ranges(
                &copied,
                true,
                offset.to_u64(),
                std::iter::once(0..CHUNK.to_u64()),
            );
            let uses = used.take();
            for (ranges, chunks) in [(&Ranges::All, len / CHUNK), (&uses[0].writes, reached)] {
                let gone_through = |(_, bytes): (u64, u64)| bytes / CHUNK.to_u64();
                let written = copied.copy_in_use(
                    ranges.chunks(&Ranges::EMPTY, len),
                    Some((ranges, copied.room().expect("memory"))),
                );
                let copy_in = gone_through(written);
                let back = gone_through(copied.merge_back(ranges.chunks(&Ranges::EMPTY, len)));
                assert_eq!((copy_in, back), (chunks.to_u64(), chunks.to_u64()));
            }
        }
        Ok(())
    }

    /// A copy holds its pages' bytes and zeros past them; once a commit's use that can write it
    /// gave its chunks their bases, a commit's copy in writes the bytes the CPU changed and leaves
    /// the copy's others, which the GPU may have written meanwhile; a completion's merge back
    /// writes the bytes the GPU changed where the CPU did not, a byte both changed keeping the
    /// CPU's, which the next copy in takes; each counts the bytes it wrote.
    #[test]
    fn a_copy_syncs_the_bytes_each_side_changed() {
        let mut pages = chunks(2);
        let home = NonNull::new(pages.as_mut_ptr().cast::<u8>()).expect("the pages");
        let len = 2 * CHUNK;
        // SAFETY: the pages are the test's own, written below only through `home`.
        unsafe { home.as_ptr().write_bytes(0x11, len) };
        // SAFETY: the pages live until the test's end, past the copy.
        let copied = unsafe { copy_of(home, len, Kind::Merges) }.expect("a copy");
        assert_eq!(bytes(copied.copy, len), vec![0x11; len]);
        // SAFETY: the copy's memory holds `TAIL` bytes past the pages'.
        let tail = bytes(unsafe { copied.copy.add(len) }, TAIL);
        assert_eq!(tail, vec![0; TAIL], "zeros past the pages' bytes");
        let (written, _) = copied.copy_in_use(
            std::iter::once(0..len / CHUNK),
            Some((&Ranges::All, copied.room().expect("memory"))),
        );
        assert_eq!(written, 0, "a commit whose use can write it");
        assert_eq!(copied.merge_back(std::iter::once(0..len / CHUNK)).0, 0);

        // The CPU writes 3 bytes of the pages; the GPU, meanwhile, a byte of the copy beside one.
        // SAFETY: inside the pages and the copy.
        unsafe {
            home.as_ptr().add(5).write_bytes(0x22, 3);
            copied.copy.as_ptr().add(8).write(0x33);
        }
        assert_eq!(copied.copy_in(std::iter::once(0..len / CHUNK)).0, 3);
        let copy = bytes(copied.copy, 16);
        assert_eq!(copy[..5], [0x11; 5]);
        assert_eq!(copy[5..8], [0x22; 3]);
        assert_eq!(copy[8..], [0x33, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x11]);

        // The GPU writes a whole word in the second chunk and a byte the CPU also writes; the CPU
        // keeps its byte, the pages take the GPU's others, and the next copy in takes the CPU's.
        let far = CHUNK + 64;
        // SAFETY: inside the pages and the copy.
        unsafe {
            copied.copy.as_ptr().add(far).write_bytes(0x44, 8);
            copied.copy.as_ptr().add(far + 8).write(0x55);
            home.as_ptr().add(far + 8).write(0x66);
        }
        assert_eq!(copied.merge_back(std::iter::once(0..len / CHUNK)).0, 1 + 8);
        let back = bytes(home, len);
        assert_eq!(back[8], 0x33);
        assert_eq!(back[far..far + 8], [0x44; 8]);
        assert_eq!(back[far + 8], 0x66);
        assert_eq!(copied.copy_in(std::iter::once(0..len / CHUNK)).0, 1);
        assert_eq!(bytes(copied.copy, len), back);
        assert_eq!(
            (
                copied.copy_in(std::iter::once(0..len / CHUNK)).0,
                copied.merge_back(std::iter::once(0..len / CHUNK)).0
            ),
            (0, 0)
        );
    }

    /// A chunk's compare finds a difference in its first word alone and in its last word alone,
    /// the two ends of its 64-byte blocks (`first_diff_block`), and none in a chunk that agrees: a
    /// completion's merge back and a commit's copy in each write the one byte that differs, and
    /// nothing where none does.
    #[test]
    fn a_chunk_s_compare_finds_a_difference_at_either_end() -> Result<(), &'static str> {
        let (same, mut other) = (chunks(1), chunks(1));
        let first = |a: &[u64], b: &[u64]| {
            // SAFETY: each is a chunk of the test's own, 8-aligned, written by no one meanwhile.
            unsafe { first_diff_block(a.as_ptr().cast(), b.as_ptr().cast(), 0) }
        };
        assert_eq!(first(&same, &other), None, "no difference");
        other[0] = 1;
        assert_eq!(first(&same, &other), Some(0), "the first word");
        other[0] = 0;
        other[WORDS - 1] = 1 << 63;
        assert_eq!(first(&same, &other), Some(CHUNK - BLOCK), "the last word");

        let mut pages = chunks(1);
        let home = NonNull::new(pages.as_mut_ptr().cast::<u8>()).ok_or("the pages")?;
        // SAFETY: the pages live until the test's end, past the copy.
        let copied = unsafe { copy_of(home, CHUNK, Kind::Merges) }.ok_or("a copy")?;
        let all = || std::iter::once(0..1);
        assert_eq!(
            copied
                .copy_in_use(all(), Some((&Ranges::All, copied.room().expect("memory"))))
                .0,
            0,
            "a base"
        );
        assert_eq!(copied.merge_back(all()).0, 0, "nothing to merge back");
        // The GPU writes the chunk's last byte, then its first.
        for at in [CHUNK - 1, 0] {
            // SAFETY: inside the copy.
            unsafe { copied.copy.as_ptr().add(at).write(0x77) };
            assert_eq!(copied.merge_back(all()).0, 1, "the byte at {at}");
            assert_eq!(bytes(home, CHUNK)[at], 0x77, "the pages' byte at {at}");
        }
        // The CPU writes the pages' last byte, then their first.
        for at in [CHUNK - 1, 0] {
            // SAFETY: inside the pages.
            unsafe { home.as_ptr().add(at).write(0x88) };
            assert_eq!(copied.copy_in(all()).0, 1, "the byte at {at}");
            assert_eq!(
                bytes(copied.copy, CHUNK)[at],
                0x88,
                "the copy's byte at {at}"
            );
        }
        assert_eq!(bytes(copied.copy, CHUNK), bytes(home, CHUNK));
        assert_eq!(
            (copied.copy_in(all()).0, copied.merge_back(all()).0),
            (0, 0)
        );
        Ok(())
    }

    /// A completion that comes after a reset of the device begun or ended since its command
    /// buffer was made writes nothing of the GPU's back into the pages, and counts the copy it
    /// left; the GPU's bytes stay in the copy. A completion with no reset since merges back as
    /// before ("Not after a reset")
    #[test]
    fn a_completion_after_a_reset_writes_nothing_back() -> Result<(), &'static str> {
        let mut pages = chunks(1);
        let home = NonNull::new(pages.as_mut_ptr().cast::<u8>()).ok_or("pages")?;
        // SAFETY: the pages outlive the copy.
        let copied = Arc::new(unsafe { copy_of(home, CHUNK, Kind::Merges) }.ok_or("copy")?);
        let used = Used::default();
        used.add(Some(&copied), true);
        let uses = used.take();
        copy_in(&uses).expect("bases");
        // SAFETY: inside the copy.
        unsafe { copied.copy.as_ptr().write_bytes(0x44, 8) };
        let (skipped, back) = (counted(SKIPPED_AT_RESET_CODE), counted(BACK_BYTES_CODE));
        merge_back(&uses, true);
        assert_eq!(bytes(home, 8), [0; 8], "the GPU's bytes reached the pages");
        assert_eq!(bytes(copied.copy, 8), [0x44; 8]);
        assert_eq!(counted(SKIPPED_AT_RESET_CODE), skipped + 1);
        assert_eq!(counted(BACK_BYTES_CODE), back);
        merge_back(&uses, false);
        assert_eq!(bytes(home, 8), [0x44; 8], "no merge with no reset since");
        assert_eq!(counted(SKIPPED_AT_RESET_CODE), skipped + 1);
        Ok(())
    }

    /// Of a writable copy's sync nanoseconds, the completion's are counted apart too, and the
    /// commit's are not ([`MERGE_NS_CODE`]).
    #[test]
    fn a_completion_counts_its_merge_s_nanoseconds_apart() -> Result<(), &'static str> {
        let mut pages = chunks(4);
        let home = NonNull::new(pages.as_mut_ptr().cast::<u8>()).ok_or("pages")?;
        let len = 4 * CHUNK;
        // SAFETY: the pages outlive the copy.
        let copied = Arc::new(unsafe { copy_of(home, len, Kind::Merges) }.ok_or("copy")?);
        let used = Used::default();
        used.add(Some(&copied), true);
        let uses = used.take();
        let merge = counted(MERGE_NS_CODE);
        copy_in(&uses).expect("bases");
        assert_eq!(
            counted(MERGE_NS_CODE),
            merge,
            "a commit's sync counted as a merge"
        );
        // SAFETY: inside the copy.
        unsafe { copied.copy.as_ptr().write_bytes(0x44, len) };
        let all = counted(NS_CODES[0]);
        merge_back(&uses, false);
        assert_eq!(bytes(home, len), vec![0x44; len]);
        assert_eq!(
            counted(MERGE_NS_CODE) - merge,
            counted(NS_CODES[0]) - all,
            "the completion's nanoseconds, all of them"
        );
        Ok(())
    }

    /// A gauge counts the most its live bytes came to in KiB, rounded up, and does not fall as
    /// they do ([`gauge_rose`]).
    #[test]
    fn a_gauge_counts_the_most_kib_live_at_once() {
        const CODE: &str = "test-copied-gauge-most-kib";
        let gauge = [AtomicU64::new(0), AtomicU64::new(0)];
        gauge_rose(&gauge, CODE, 1);
        assert_eq!(counted(CODE), 1);
        gauge_rose(&gauge, CODE, 2047);
        assert_eq!(counted(CODE), 2);
        gauge[0].fetch_sub(2048, Ordering::AcqRel);
        gauge_rose(&gauge, CODE, 1024);
        assert_eq!(counted(CODE), 2, "below the most");
        gauge_rose(&gauge, CODE, 2048);
        assert_eq!(counted(CODE), 3);
    }

    /// A copy of pages whose GPU writes reach them holds no base until a commit's use can write
    /// it: a copy made, and one that commits only read, hold none, the copy holding the bytes
    /// the two sides agree on.
    #[test]
    fn a_copy_only_read_holds_no_base() -> Result<(), &'static str> {
        let len = 4 * CHUNK;
        let mut pages = chunks(4);
        let home = NonNull::new(pages.as_mut_ptr().cast::<u8>()).ok_or("pages")?;
        // SAFETY: the pages outlive the copy.
        let copied = Arc::new(unsafe { copy_of(home, len, Kind::Merges) }.ok_or("copy")?);
        assert_eq!(copied.base_bytes(), 0, "a base as the copy was made");
        let used = Used::default();
        used.add(Some(&copied), false);
        copy_in(&used.take()).expect("bases");
        assert_eq!(
            copied.base_bytes(),
            0,
            "a base after a commit that only reads"
        );
        Ok(())
    }

    /// A commit's use that can write a copy gives each chunk its writes reach a base, and no
    /// other chunk; the chunks a later use writes take theirs then.
    #[test]
    fn a_write_gives_the_chunks_it_reaches_a_base_each() -> Result<(), &'static str> {
        let len = 4 * CHUNK;
        let mut pages = chunks(4);
        let home = NonNull::new(pages.as_mut_ptr().cast::<u8>()).ok_or("pages")?;
        // SAFETY: the pages outlive the copy.
        let copied = Arc::new(unsafe { copy_of(home, len, Kind::Merges) }.ok_or("copy")?);
        let (one, three) = (CHUNK.to_u64(), 3 * CHUNK.to_u64());
        let used = Used::default();
        used.add_ranges(&copied, false, 0, std::iter::once(0..len.to_u64()));
        used.add_ranges(&copied, true, 0, [one + 8..one + 16, three..three + 1]);
        copy_in(&used.take()).expect("bases");
        assert_eq!(copied.base_bytes(), 2 * CHUNK.to_u64(), "chunks 1 and 3");
        let used = Used::default();
        used.add(Some(&copied), true);
        copy_in(&used.take()).expect("bases");
        assert_eq!(copied.base_bytes(), len.to_u64(), "every chunk");
        Ok(())
    }

    /// A chunk takes the CPU's bytes before its first write, at the commit whose use can write
    /// it; the GPU's bytes reach the pages at the completion, a byte the CPU wrote meanwhile
    /// keeping the CPU's; the next commit takes the CPU's, counted by the byte.
    #[test]
    fn a_chunk_first_written_syncs_the_bytes_each_side_changed() -> Result<(), &'static str> {
        let len = 2 * CHUNK;
        let mut pages = chunks(2);
        let home = NonNull::new(pages.as_mut_ptr().cast::<u8>()).ok_or("pages")?;
        // SAFETY: the pages outlive the copy.
        let copied = Arc::new(unsafe { copy_of(home, len, Kind::Merges) }.ok_or("copy")?);
        let at = CHUNK + 32;
        // SAFETY: inside the pages.
        unsafe { home.as_ptr().add(at).write_bytes(0x22, 3) };
        let used = Used::default();
        used.add_ranges(
            &copied,
            true,
            0,
            std::iter::once(CHUNK.to_u64()..len.to_u64()),
        );
        let uses = used.take();
        let copied_in = counted(IN_BYTES_CODE);
        copy_in(&uses).expect("bases");
        assert_eq!(counted(IN_BYTES_CODE), copied_in + 3, "the CPU's bytes");
        assert_eq!(bytes(copied.copy, len), bytes(home, len));
        // SAFETY: inside the pages and the copy.
        unsafe {
            copied.copy.as_ptr().add(at + 8).write_bytes(0x44, 8);
            copied.copy.as_ptr().add(at + 16).write(0x55);
            home.as_ptr().add(at + 16).write(0x66);
        }
        merge_back(&uses, false);
        let back = bytes(home, len);
        assert_eq!(back[at..at + 3], [0x22; 3]);
        assert_eq!(back[at + 8..at + 16], [0x44; 8]);
        assert_eq!(back[at + 16], 0x66, "the CPU's byte kept");
        let copied_in = counted(IN_BYTES_CODE);
        copy_in(&uses).expect("bases");
        assert_eq!(counted(IN_BYTES_CODE), copied_in + 1, "the CPU's byte");
        assert_eq!(bytes(copied.copy, len), back);
        Ok(())
    }

    /// A write of the CPU's into a copy through rt outside any command buffer (`replaceRegion:` of
    /// a texture over it), after commits that only read the copy, keeps its bytes there: the sync
    /// before it gives the chunks it reaches their bases, so a later commit's read compares the
    /// pages with the bases and leaves the bytes, and a completion whose work can write them
    /// writes them into the pages ("Written on the CPU through rt").
    #[test]
    fn a_cpu_write_through_rt_stays_until_a_completion_writes_it() -> Result<(), &'static str> {
        let len = 2 * CHUNK;
        let mut pages = chunks(2);
        let home = NonNull::new(pages.as_mut_ptr().cast::<u8>()).ok_or("pages")?;
        // SAFETY: the pages outlive the copy.
        let copied = Arc::new(unsafe { copy_of(home, len, Kind::Merges) }.ok_or("copy")?);
        let read_all = || {
            let used = Used::default();
            used.add(Some(&copied), false);
            copy_in(&used.take()).expect("bases");
        };
        read_all();
        let texture = Used::default();
        let at = CHUNK + 64;
        texture.add_ranges(&copied, true, at.to_u64(), std::iter::once(0..16));
        assert_eq!(copied.base_bytes(), 0, "a read gives no base");
        sync_in(&texture.take(), false).expect("bases");
        assert_eq!(
            copied.base_bytes(),
            CHUNK.to_u64(),
            "the chunk the write reaches"
        );
        // SAFETY: inside the copy, as rt writes it.
        unsafe { copied.copy.as_ptr().add(at).write_bytes(0x5a, 16) };
        read_all();
        // SAFETY: inside the copy.
        let kept = bytes(unsafe { copied.copy.add(at) }, 16);
        assert_eq!(kept, [0x5a; 16], "kept");
        // SAFETY: inside the pages.
        let pages_now = bytes(unsafe { home.add(at) }, 16);
        assert_eq!(pages_now, [0; 16], "not written yet");
        let write = Used::default();
        write.add_ranges(&copied, true, CHUNK.to_u64(), std::iter::once(0..1));
        let uses = write.take();
        copy_in(&uses).expect("bases");
        merge_back(&uses, false);
        // SAFETY: inside the pages.
        let pages_now = bytes(unsafe { home.add(at) }, 16);
        assert_eq!(pages_now, [0x5a; 16], "written at the completion");
        Ok(())
    }

    /// A chunk given no base is never read as one: in the tests its words hold a mark
    /// (`base::UNGIVEN`) until it is given one, which a read would take for the bytes the two sides
    /// agreed on. A commit's compare of such a chunk, against the copy, writes nothing where the
    /// pages and the copy agree; a merge back goes through none of it, though the GPU wrote it; a
    /// CPU write's sync gives the chunks it reaches their base from the pages' bytes its compare
    /// read, which the copy then holds, not the mark; and the compare of a chunk given one, against
    /// its base, writes nothing where they agree.
    #[test]
    fn a_chunk_with_no_base_is_never_read_as_one() -> Result<(), &'static str> {
        let len = 2 * CHUNK;
        let mut pages = chunks(2);
        let home = NonNull::new(pages.as_mut_ptr().cast::<u8>()).ok_or("pages")?;
        // SAFETY: the pages outlive the copy.
        let copied = Arc::new(unsafe { copy_of(home, len, Kind::Merges) }.ok_or("copy")?);
        let all = || std::iter::once(0..2);
        let whole = len.to_u64();
        assert_eq!(copied.copy_in(all()), (0, whole), "compared with the copy");
        // SAFETY: inside the copy, as the GPU writes it.
        unsafe { copied.copy.as_ptr().write_bytes(0x44, 8) };
        assert_eq!(copied.merge_back(all()), (0, 0), "no chunk has a base");
        assert_eq!(bytes(home, 8), [0; 8], "the pages unwritten");
        let texture = Used::default();
        texture.add_ranges(&copied, true, 0, std::iter::once(0..whole));
        sync_in(&texture.take(), false).expect("bases");
        assert_eq!(bytes(copied.copy, 8), [0; 8], "the pages' bytes taken back");
        {
            let mut base = copied.base.lock();
            for chunk in 0..2 {
                let given = base.of(chunk).ok_or("a base")?;
                let zeros = given.iter().all(|&w| w == 0);
                assert!(zeros, "chunk {chunk}: the copy's bytes");
            }
        }
        assert_eq!(copied.copy_in(all()), (0, whole), "compared with the bases");
        let merged = copied.merge_back(all());
        assert_eq!(merged, (0, whole), "merged against the bases");
        Ok(())
    }

    /// A chunk takes its base from the pages' bytes its commit's compare read, which the copy took,
    /// not from the pages read again: a write of the guest's into the pages between the compare
    /// and the give is not in the copy after that commit, a completion whose work wrote nothing
    /// leaves it in the pages, and the next commit, which only reads the copy, writes it into the
    /// copy. A base read from the pages after the compare would hold the write already: the
    /// completion would put the copy's old bytes back over it, and no commit would copy it in.
    #[test]
    fn a_guest_write_between_compare_and_give_reaches_the_copy_next() -> Result<(), &'static str> {
        let len = 2 * CHUNK;
        let mut pages = chunks(2);
        let home = NonNull::new(pages.as_mut_ptr().cast::<u8>()).ok_or("pages")?;
        // SAFETY: the pages outlive the copy.
        let copied = Arc::new(unsafe { copy_of(home, len, Kind::Merges) }.ok_or("copy")?);
        let at = CHUNK + 40;
        let wrote = std::rc::Rc::new(std::cell::Cell::new(false));
        let guest_wrote = std::rc::Rc::clone(&wrote);
        BEFORE_GIVE.set(Some(Box::new(move |chunk| {
            if chunk == 1 && !guest_wrote.replace(true) {
                // SAFETY: inside the pages, which outlive the hook, taken back below.
                unsafe { home.as_ptr().add(at).write_bytes(0x77, 8) };
            }
        })));
        let write = Used::default();
        write.add_ranges(
            &copied,
            true,
            0,
            std::iter::once(CHUNK.to_u64()..len.to_u64()),
        );
        let uses = write.take();
        copy_in(&uses).expect("bases");
        BEFORE_GIVE.set(None);
        assert!(wrote.get(), "the guest wrote before the give");
        assert_eq!(copied.base_bytes(), CHUNK.to_u64(), "chunk 1's base");
        // SAFETY: inside the copy.
        let in_copy = bytes(unsafe { copied.copy.add(at) }, 8);
        assert_eq!(in_copy, [0; 8], "not in the copy after its commit");
        merge_back(&uses, false);
        // SAFETY: inside the pages.
        let in_pages = bytes(unsafe { home.add(at) }, 8);
        assert_eq!(in_pages, [0x77; 8], "kept by the completion");
        let read = Used::default();
        read.add(Some(&copied), false);
        copy_in(&read.take()).expect("bases");
        assert_eq!(
            bytes(copied.copy, len),
            bytes(home, len),
            "in the copy at the next commit"
        );
        Ok(())
    }

    /// A copy whose writes are dropped keeps no base and never writes its pages: a commit whose
    /// use can write it writes the whole of the pages into it, which puts back every byte the GPU
    /// changed, a byte both sides changed among them, and takes the CPU's, and so does the next
    /// sync after it; a completion leaves it as it is, a use that can write it among its uses.
    /// Each commit is counted, with the bytes it went through, by kind.
    #[test]
    fn a_dropping_copy_takes_its_pages_whole_at_each_commit_and_never_writes_them() {
        let mut pages = chunks(2);
        let home = NonNull::new(pages.as_mut_ptr().cast::<u8>()).expect("the pages");
        let len = 2 * CHUNK;
        // SAFETY: the pages are the test's own, written below only through `home`.
        unsafe { home.as_ptr().write_bytes(0x11, len) };
        // SAFETY: the pages live until the test's end, past the copy.
        let copied = unsafe { copy_of(home, len, Kind::Drops) }.expect("a copy");
        assert!(copied.kind.drops());
        assert_eq!(copied.base.lock().chunks(), 0, "no base");
        let copied = Arc::new(copied);

        // The GPU writes a word in the first chunk and a byte in the second, which the CPU also
        // writes, and the CPU 2 bytes elsewhere.
        let far = CHUNK + 64;
        // SAFETY: inside the pages and the copy.
        unsafe {
            copied.copy.as_ptr().add(16).write_bytes(0x44, 8);
            copied.copy.as_ptr().add(far).write(0x55);
            home.as_ptr().add(far).write(0x66);
            home.as_ptr().add(32).write_bytes(0x22, 2);
        }
        let used = Used::default();
        used.add(Some(&copied), true);
        let uses = used.take();
        assert!(!writes(&uses), "nothing for its completion to sync");
        merge_back(&uses, false);
        let mut gpu = vec![0x11; len];
        gpu[16..24].fill(0x44);
        gpu[far] = 0x55;
        assert_eq!(
            bytes(copied.copy, len),
            gpu,
            "the GPU's bytes, until a commit"
        );
        let mut cpu = vec![0x11; len];
        cpu[far] = 0x66;
        cpu[32..34].fill(0x22);
        assert_eq!(bytes(home, len), cpu, "the pages hold only the CPU's bytes");

        let codes = [COMMITS_CODES[1], BYTES_CODES[1]];
        let counts = codes.map(counted);
        copy_in(&uses).expect("bases");
        assert_eq!(
            bytes(copied.copy, len),
            cpu,
            "the pages' bytes, the GPU's dropped"
        );
        assert_eq!(bytes(home, len), cpu, "the pages are never written");
        assert_eq!(
            codes.map(counted),
            [counts[0] + 1, counts[1] + len.to_u64()]
        );
        assert_eq!(
            copied.copy_in(std::iter::once(0..len / CHUNK)).0,
            len.to_u64(),
            "whole at each"
        );
    }

    /// A command buffer's completion merges back only the copies a use of which can write them:
    /// one whose uses all read it keeps the bytes the GPU changed in it after the commit (none, in
    /// Metal's run of such work) and its pages theirs, whether or not its writes are dropped; a
    /// use that can write a copy noted after reads of it makes its uses writing.
    #[test]
    fn a_completion_merges_only_the_copies_its_uses_can_write() {
        let len = CHUNK;
        let mut made = Vec::new();
        for kind in [Kind::Merges, Kind::Drops, Kind::Merges] {
            let mut pages = chunks(1);
            let home = NonNull::new(pages.as_mut_ptr().cast::<u8>()).expect("the pages");
            // SAFETY: the pages are the test's own, written below only through `home`.
            unsafe { home.as_ptr().write_bytes(0x11, len) };
            // SAFETY: the pages live until the test's end, past the copy.
            let copied = Arc::new(unsafe { copy_of(home, len, kind) }.expect("a copy"));
            made.push((pages, home, copied));
        }
        let used = Used::default();
        let [
            (_, read_home, read),
            (_, dropped_home, dropped),
            (_, written_home, written),
        ] = &made[..]
        else {
            unreachable!("three copies");
        };
        used.add(Some(read), false);
        used.add(Some(dropped), false);
        used.add(Some(written), false);
        used.add(Some(written), true);
        used.add(None, true);
        let copies = used.take();
        let uses: Vec<bool> = copies.iter().map(|u| !u.writes.is_empty()).collect();
        assert_eq!(uses, [false, false, true], "each copy once");
        assert!(writes(&copies));
        assert!(used.take().is_empty(), "taken");
        copy_in(&copies).expect("bases");
        for (_, _, copied) in &made {
            // SAFETY: inside the copy, as the GPU writes it once its command buffer is committed.
            unsafe { copied.copy.as_ptr().write_bytes(0x44, 8) };
        }
        merge_back(&copies, false);
        assert_eq!(bytes(*read_home, 8), [0x11; 8], "a read copy's pages");
        assert_eq!(
            bytes(read.copy, 8),
            [0x44; 8],
            "a read copy keeps its bytes"
        );
        assert_eq!(bytes(*dropped_home, 8), [0x11; 8]);
        assert_eq!(bytes(dropped.copy, 8), [0x44; 8], "nothing put back");
        assert_eq!(bytes(*written_home, 8), [0x44; 8], "merged back");
        assert!(!writes(&copies[..2]));
    }

    /// A copy's release runs as the copy goes, once.
    #[test]
    fn a_copy_s_release_runs_as_it_goes() {
        let mut pages = chunks(1);
        let home = NonNull::new(pages.as_mut_ptr().cast::<u8>()).expect("the pages");
        // SAFETY: the pages live until the test's end, past the copy.
        let copied = unsafe { copy_of(home, CHUNK, Kind::Merges) }.expect("a copy");
        let ran = Arc::new(AtomicUsize::new(0));
        let runs = Arc::clone(&ran);
        *copied.release.lock() = Some(Box::new(move || {
            runs.fetch_add(1, Ordering::SeqCst);
        }));
        let held = Arc::new(copied);
        let other = Arc::clone(&held);
        drop(held);
        assert_eq!(ran.load(Ordering::SeqCst), 0, "held still");
        drop(other);
        assert_eq!(ran.load(Ordering::SeqCst), 1);
    }

    /// A store writes the bytes that changed, and of those only where the other side's byte is
    /// still the old one: all 8 in one store, else byte by byte.
    #[test]
    fn a_store_writes_only_the_bytes_to_be_written() {
        let mut word = [0_u64; 1];
        let to = word.as_mut_ptr().cast::<u8>();
        let (was, new) = (0x0101_0101_0101_0101_u64, 0x0202_0202_0202_0202_u64);
        word[0] = was;
        // SAFETY: `to` is the word's 8 bytes, 8-aligned.
        assert_eq!(unsafe { store(to, new, was, None) }, 8);
        assert_eq!(word[0], new);
        let mut changed = was.to_ne_bytes();
        changed[3] = 0x09;
        let other = u64::from_ne_bytes(changed);
        word[0] = other;
        // SAFETY: as above.
        assert_eq!(unsafe { store(to, new, was, Some(other)) }, 7);
        let mut kept = new.to_ne_bytes();
        kept[3] = 0x09;
        assert_eq!(word[0], u64::from_ne_bytes(kept));
    }

    /// A store answers and leaves what a loop over the bytes does, for each set of a word's bytes
    /// changed, by a bit of each byte at a time and by all, with the other side's word as it was,
    /// and changed in one of the bytes or in all; and so does the count of the bytes changed.
    #[test]
    fn a_store_does_what_a_loop_over_the_bytes_does() {
        let was = 0x0180_7fff_00a5_4210_u64;
        let bits = (0..8).map(|bit| 1_u8 << bit).chain([0xff]);
        for (set, bits) in (0..256_u32).flat_map(|set| bits.clone().map(move |bits| (set, bits))) {
            let within = |j: usize| set >> j & 1 == 1;
            let differ = u64::from_ne_bytes(std::array::from_fn(|j| match within(j) {
                true => bits,
                false => 0,
            }));
            assert_eq!(
                changed_bytes(differ),
                u64::from(set.count_ones()),
                "{differ:#x}"
            );
            let new = was ^ differ;
            let one = |j: usize| was ^ (0x10 << (8 * j));
            let others = (0..8).map(one).chain([was, !was]).map(Some);
            for other in others.chain([None]) {
                let mut word = [other.unwrap_or(was)];
                let mut expected = word[0].to_ne_bytes();
                let mut count = 0;
                for (j, byte) in expected.iter_mut().enumerate() {
                    if within(j) && *byte == was.to_ne_bytes()[j] {
                        *byte = new.to_ne_bytes()[j];
                        count += 1;
                    }
                }
                // SAFETY: the word's 8 bytes, 8-aligned.
                let written = unsafe { store(word.as_mut_ptr().cast(), new, was, other) };
                let answer = (word[0].to_ne_bytes(), written);
                assert_eq!(answer, (expected, count), "{new:#x} over {other:x?}");
            }
        }
    }

    /// A chunk whose changed words lie in blocks apart, the first and the last among them, has each
    /// written, and no other counted: by a merge back, and by a copy in of a chunk with a base and
    /// of one with none.
    #[test]
    fn each_changed_block_of_a_chunk_is_synced() -> Result<(), &'static str> {
        let changed = [0, 7, 8, 63, 64, 248, 256, 504, WORDS - 1];
        let change = |at: NonNull<u8>, byte: u8| {
            for word in changed {
                // SAFETY: inside a chunk of the copy's or of the pages', at `at`.
                unsafe { at.as_ptr().add(8 * word + 3).write(byte) };
            }
        };
        let count = changed.len().to_u64();
        let mut pages = chunks(1);
        let home = NonNull::new(pages.as_mut_ptr().cast::<u8>()).ok_or("the pages")?;
        // SAFETY: the pages outlive the copy.
        let copied = unsafe { copy_of(home, CHUNK, Kind::Merges) }.ok_or("a copy")?;
        let all = || std::iter::once(0..1);
        change(home, 0x11);
        assert_eq!(copied.copy_in(all()).0, count, "with no base");
        assert_eq!(bytes(copied.copy, CHUNK), bytes(home, CHUNK));
        let room = copied.room().map_err(|_| "no memory")?;
        assert_eq!(copied.copy_in_use(all(), Some((&Ranges::All, room))).0, 0);
        change(home, 0x22);
        assert_eq!(copied.copy_in(all()).0, count, "with a base");
        assert_eq!(bytes(copied.copy, CHUNK), bytes(home, CHUNK));
        change(copied.copy, 0x33);
        assert_eq!(copied.merge_back(all()).0, count, "merged back");
        assert_eq!(bytes(copied.copy, CHUNK), bytes(home, CHUNK));
        assert_eq!(
            (copied.copy_in(all()).0, copied.merge_back(all()).0),
            (0, 0)
        );
        Ok(())
    }

    /// A length of no whole number of chunks takes no copy, and nor does one past the memory.
    #[test]
    fn a_copy_is_of_whole_chunks() {
        let mut pages = chunks(1);
        let home = NonNull::new(pages.as_mut_ptr().cast::<u8>()).expect("the pages");
        // SAFETY: the pages are the test's own, past any copy.
        assert!(unsafe { copy_of(home, CHUNK / 2, Kind::Merges) }.is_none());
        // SAFETY: as above.
        assert!(unsafe { copy_of(home, 0, Kind::Merges) }.is_none());
        let mut memory = chunks(1);
        let copy = NonNull::new(memory.as_mut_ptr().cast::<u8>()).expect("the memory");
        let small = (copy, CHUNK / 2, None);
        // SAFETY: the pages are the test's own; the memory's first half is the copy's.
        assert!(unsafe { Copied::new(home, CHUNK, Kind::Merges, small) }.is_none());
    }

    /// A copy of unchanging pages keeps no base and is never copied in: its bytes are the pages'
    /// as it was made, whatever a process that said they would not change writes there since,
    /// until a completion of a command buffer that can write it, which writes the whole of the
    /// pages into it again, dropping the GPU's writes; the pages are never written. A completion
    /// whose uses only read it leaves it as it is.
    #[test]
    fn an_unchanging_copy_reads_its_pages_once_until_a_write_is_dropped() {
        let mut pages = chunks(2);
        let home = NonNull::new(pages.as_mut_ptr().cast::<u8>()).expect("the pages");
        let len = 2 * CHUNK;
        // SAFETY: the pages are the test's own, written below only through `home`.
        unsafe { home.as_ptr().write_bytes(0x11, len) };
        let kind = Kind::Unchanging {
            copy_on_write: true,
        };
        // SAFETY: the pages live until the test's end, past the copy.
        let copied = Arc::new(unsafe { copy_of(home, len, kind) }.expect("a copy"));
        assert!(copied.kind.drops());
        assert_eq!(copied.base.lock().chunks(), 0, "no base");
        assert_eq!(bytes(copied.copy, len), vec![0x11; len]);

        // A process that said the pages would not change writes 3 bytes of them; the GPU, a word
        // of the copy.
        // SAFETY: inside the pages and the copy.
        unsafe {
            home.as_ptr().add(5).write_bytes(0x22, 3);
            copied.copy.as_ptr().add(CHUNK + 16).write_bytes(0x44, 8);
        }
        let read = Used::default();
        read.add(Some(&copied), false);
        let reads = read.take();
        copy_in(&reads).expect("bases");
        assert_eq!(
            copied.copy_in(std::iter::once(0..len / CHUNK)).0,
            0,
            "never copied in"
        );
        merge_back(&reads, false);
        let mut gpu = vec![0x11; len];
        gpu[CHUNK + 16..CHUNK + 24].fill(0x44);
        assert_eq!(
            bytes(copied.copy, len),
            gpu,
            "the make's bytes and the GPU's"
        );

        let written = Used::default();
        written.add(Some(&copied), true);
        merge_back(&written.take(), false);
        let mut cpu = vec![0x11; len];
        cpu[5..8].fill(0x22);
        assert_eq!(
            bytes(copied.copy, len),
            cpu,
            "the pages' bytes, the GPU's dropped"
        );
        assert_eq!(bytes(home, len), cpu, "the pages are never written");
        assert_eq!(copied.copy_whole(), len.to_u64());
    }

    /// A read of a copy whose writes are dropped writes the chunks it reaches from the pages, as
    /// they are, whether or not they changed, and no others; a later read that reaches the rest
    /// writes the rest ("Writes dropped").
    #[test]
    fn a_read_of_a_dropping_copy_writes_the_chunks_it_reaches_alone() {
        let mut pages = chunks(4);
        let home = NonNull::new(pages.as_mut_ptr().cast::<u8>()).expect("the pages");
        let len = 4 * CHUNK;
        // SAFETY: the pages are the test's own, written below only through `home`.
        unsafe { home.as_ptr().write_bytes(0x11, len) };
        // SAFETY: the pages live until the test's end, past the copy.
        let copied = Arc::new(unsafe { copy_of(home, len, Kind::Drops) }.expect("a copy"));
        // SAFETY: inside the pages.
        unsafe { home.as_ptr().write_bytes(0x22, len) };
        let (chunk, end) = (CHUNK.to_u64(), len.to_u64());

        // A blit's read of the second chunk: that chunk alone takes the CPU's bytes.
        let used = Used::default();
        used.add_ranges(&copied, false, 0, std::iter::once(chunk..2 * chunk));
        copy_in(&used.take()).expect("bases");
        let mut want = vec![0x11; len];
        want[CHUNK..2 * CHUNK].fill(0x22);
        assert_eq!(bytes(copied.copy, len), want, "the chunk read alone");

        // A later read of the rest writes the rest.
        used.add_ranges(&copied, false, 0, [0..chunk, 2 * chunk..end]);
        let uses = used.take();
        let rest = uses[0].reads.chunks(&uses[0].writes, len);
        assert_eq!(copied.copy_drops(rest, false), (3 * chunk, 3 * chunk));
        assert_eq!(bytes(copied.copy, len), vec![0x22; len], "the rest");

        // A read of a chunk that did not change writes it all the same, with no compare.
        let again = std::iter::once(1..2);
        assert_eq!(copied.copy_drops(again, false), (chunk, chunk));
    }

    /// A copy whose writes are dropped is written whole, whatever a read reaches, while a command
    /// buffer that can write it is in flight, and at the first read after the last such one
    /// completed, which puts back what the GPU wrote; then each read writes the chunks it reaches
    /// alone again ("Writes dropped").
    #[test]
    fn a_dropping_copy_is_written_whole_while_a_writer_is_in_flight_and_after_it() {
        let mut pages = chunks(2);
        let home = NonNull::new(pages.as_mut_ptr().cast::<u8>()).expect("the pages");
        let len = 2 * CHUNK;
        let first = || std::iter::once(0..1);
        // SAFETY: the pages are the test's own, written below only through `home`.
        unsafe { home.as_ptr().write_bytes(0x11, len) };
        // SAFETY: the pages live until the test's end, past the copy.
        let copied = Arc::new(unsafe { copy_of(home, len, Kind::Drops) }.expect("a copy"));
        let (chunk, whole) = (CHUNK.to_u64(), len.to_u64());
        assert_eq!(copied.copy_drops(first(), false).0, chunk, "the chunk read");

        // A command buffer that can write it, committed: whole at its commit and at each read
        // while it is in flight.
        let used = Used::default();
        used.add(Some(&copied), true);
        let uses = used.take();
        let in_flight = InFlightDrops::new(&uses);
        assert_eq!(copied.writers_in_flight.load(Ordering::Acquire), 1);
        assert_eq!(
            copied.copy_drops(first(), true).0,
            whole,
            "whole at its commit"
        );
        assert_eq!(
            copied.copy_drops(first(), false).0,
            whole,
            "whole while in flight"
        );
        // Its GPU writes the second chunk, then it completes.
        // SAFETY: inside the copy.
        unsafe { copied.copy.as_ptr().add(CHUNK + 16).write(0x99) };
        drop(in_flight);
        assert_eq!(copied.writers_in_flight.load(Ordering::Acquire), 0);

        // The first read after it is whole, the GPU's byte put back; the next, its chunk alone.
        assert_eq!(copied.copy_drops(first(), false).0, whole, "whole after it");
        assert_eq!(
            bytes(copied.copy, len),
            vec![0x11; len],
            "the GPU's byte put back"
        );
        assert_eq!(
            copied.copy_drops(first(), false).0,
            chunk,
            "the chunk read alone again"
        );
    }

    /// A buffer's use, and a texture's over a buffer, sync only the chunks of their own bytes in
    /// the copy, from the buffer's offset in it, and leave the copy's other chunks as they are; a
    /// two-plane texture, or one over none of its buffer's bytes, syncs every byte of the buffer,
    /// and a texture over no live buffer the whole of the copy.
    #[test]
    fn buffer_and_texture_spans_scope_syncs_and_keep_fallbacks() {
        let mut pages = chunks(4);
        let home = NonNull::new(pages.as_mut_ptr().cast::<u8>()).expect("the pages");
        let len = 4 * CHUNK;
        let c = CHUNK.to_u64();
        // SAFETY: the pages are the test's own, written below only through `home`.
        unsafe { home.as_ptr().write_bytes(0x11, len) };
        // SAFETY: the pages live until the test's end, past the copy.
        let copied = Arc::new(unsafe { copy_of(home, len, Kind::Merges) }.expect("a copy"));

        // 1. Sub-buffer at non-zero offset (chunk 1) leaves chunks 0, 2, 3 untouched.
        let used = Used::default();
        used.add_ranges(&copied, true, c, std::iter::once(0..256));
        let uses = used.take();
        assert_eq!(
            uses[0].writes,
            Ranges::Known(std::iter::once(CHUNK..CHUNK + 256).collect())
        );
        // SAFETY: offsets lie within `len`.
        unsafe {
            home.as_ptr().write(0x22);
            home.as_ptr().add(CHUNK).write(0x33);
        }
        copy_in(&uses).expect("bases");
        // SAFETY: offsets lie within `len`; the GPU's writes, once the command buffer is committed.
        unsafe {
            copied.copy.as_ptr().add(8).write(0x44);
            copied.copy.as_ptr().add(CHUNK + 8).write(0x55);
        }
        merge_back(&uses, false);
        assert_eq!(bytes(copied.copy, 1), [0x11], "chunk 0 not copied in");
        assert_eq!(
            bytes(copied.copy, CHUNK + 1)[CHUNK],
            0x33,
            "chunk 1 copied in"
        );
        assert_eq!(bytes(home, 9)[8], 0x11, "chunk 0 not merged back");
        assert_eq!(
            bytes(home, CHUNK + 9)[CHUNK + 8],
            0x55,
            "chunk 1 merged back"
        );

        // 2. Single-plane texture over a sub-buffer syncs only its texel range (chunk 2).
        let used = Used::default();
        let tex_range = c..2 * c;
        used.add_span(
            &copied,
            false,
            texture_span(Some((c, 2 * c, &tex_range)), false),
        );
        let uses = used.take();
        assert_eq!(
            uses[0].reads,
            Ranges::Known(std::iter::once(2 * CHUNK..3 * CHUNK).collect())
        );

        // 3. Two-plane texture covers the entire backing buffer (chunks 1..3), not just plane 0.
        let used = Used::default();
        let plane0 = 0..c;
        used.add_span(&copied, true, texture_span(Some((c, 2 * c, &plane0)), true));
        let uses = used.take();
        assert_eq!(
            uses[0].writes,
            Ranges::Known(std::iter::once(CHUNK..3 * CHUNK).collect())
        );

        // 4. Empty `over()` range spans the full backing buffer; missing backing buffer -> `All`.
        let used = Used::default();
        let empty = 0..0;
        used.add_span(
            &copied,
            false,
            texture_span(Some((c, 2 * c, &empty)), false),
        );
        let uses = used.take();
        assert_eq!(
            uses[0].reads,
            Ranges::Known(std::iter::once(CHUNK..3 * CHUNK).collect())
        );

        let used = Used::default();
        used.add_span(&copied, true, texture_span(None, false));
        let uses = used.take();
        assert_eq!(uses[0].reads, Ranges::All);
        assert_eq!(uses[0].writes, Ranges::All);
    }

    /// A use that writes a buffer's bytes of a copy whose writes are dropped, and reaches no other
    /// chunk, still has the whole of the pages written into the copy at its commit, which puts
    /// back the GPU's byte in a chunk the use does not reach and takes the CPU's there; and while
    /// it is in flight and at the first read after it, a read of another chunk does too ("Writes
    /// dropped"), whatever bytes the uses reach.
    #[test]
    fn a_narrowed_write_of_a_dropping_copy_still_writes_it_whole() {
        let mut pages = chunks(4);
        let home = NonNull::new(pages.as_mut_ptr().cast::<u8>()).expect("the pages");
        let len = 4 * CHUNK;
        let (chunk, whole) = (CHUNK.to_u64(), len.to_u64());
        // SAFETY: the pages are the test's own, written below only through `home`.
        unsafe { home.as_ptr().write_bytes(0x11, len) };
        // SAFETY: the pages live until the test's end, past the copy.
        let copied = Arc::new(unsafe { copy_of(home, len, Kind::Drops) }.expect("a copy"));

        // A buffer of 256 bytes at the copy's second chunk, bound where a shader can write it.
        let used = Used::default();
        used.add_ranges(&copied, true, chunk, std::iter::once(0..256));
        let uses = used.take();
        let span = Ranges::Known(std::iter::once(CHUNK..CHUNK + 256).collect());
        assert_eq!((&uses[0].reads, &uses[0].writes), (&Ranges::EMPTY, &span));
        // The GPU wrote a byte of the last chunk; the CPU writes a byte of the first.
        // SAFETY: inside the copy and the pages.
        unsafe {
            copied.copy.as_ptr().add(3 * CHUNK + 8).write(0x44);
            home.as_ptr().add(8).write(0x22);
        }
        let bytes_code = BYTES_CODES[kind_at(Kind::Drops)];
        let before = counted(bytes_code);
        copy_in(&uses).expect("bases");
        let mut want = vec![0x11; len];
        want[8] = 0x22;
        assert_eq!(bytes(copied.copy, len), want, "the whole of the pages");
        assert_eq!(counted(bytes_code), before + whole, "whole at its commit");

        let in_flight = InFlightDrops::new(&uses);
        let third = || std::iter::once(2..3);
        assert_eq!(copied.copy_drops(third(), false).0, whole, "in flight");
        drop(in_flight);
        assert_eq!(copied.copy_drops(third(), false).0, whole, "after");
        assert_eq!(copied.copy_drops(third(), false).0, chunk, "its chunk");
    }

    /// A use that writes a buffer's bytes of a copy of unchanging pages, and reaches no other
    /// chunk, still has the whole of the pages written into the copy again at its completion,
    /// which puts back the GPU's byte in a chunk the use does not reach ("Unchanging pages").
    #[test]
    fn a_narrowed_write_of_an_unchanging_copy_puts_it_back_whole() {
        let mut pages = chunks(4);
        let home = NonNull::new(pages.as_mut_ptr().cast::<u8>()).expect("the pages");
        let len = 4 * CHUNK;
        // SAFETY: the pages are the test's own, written below only through `home`.
        unsafe { home.as_ptr().write_bytes(0x11, len) };
        let kind = Kind::Unchanging {
            copy_on_write: false,
        };
        // SAFETY: the pages live until the test's end, past the copy.
        let copied = Arc::new(unsafe { copy_of(home, len, kind) }.expect("a copy"));

        let used = Used::default();
        used.add_ranges(&copied, true, CHUNK.to_u64(), std::iter::once(0..256));
        let uses = used.take();
        assert_eq!(
            uses[0].writes,
            Ranges::Known(std::iter::once(CHUNK..CHUNK + 256).collect())
        );
        // The GPU writes a byte inside the buffer and one in the last chunk.
        // SAFETY: inside the copy.
        unsafe {
            copied.copy.as_ptr().add(CHUNK + 8).write(0x44);
            copied.copy.as_ptr().add(3 * CHUNK + 8).write(0x55);
        }
        let before = counted(RESTORED_BYTES_CODE);
        copy_in(&uses).expect("bases");
        merge_back(&uses, false);
        assert_eq!(bytes(copied.copy, len), vec![0x11; len], "put back");
        assert_eq!(bytes(home, len), vec![0x11; len], "pages unwritten");
        assert_eq!(counted(RESTORED_BYTES_CODE), before + len.to_u64());
    }

    /// A buffer's use of a copy whose GPU writes reach its pages compares only the chunks of the
    /// buffer's bytes, at the commit and at the completion, where a use of every byte compares
    /// the whole of the copy at each; the pages and the copy end with the same bytes either way,
    /// the CPU's byte copied in and the GPU's merged back, each counted once.
    #[test]
    fn a_narrowed_use_of_a_merging_copy_compares_only_its_chunks() {
        let len = 4 * CHUNK;
        let codes = [
            BYTES_CODES[kind_at(Kind::Merges)],
            IN_BYTES_CODE,
            BACK_BYTES_CODE,
        ];
        let mut ends = Vec::new();
        for narrowed in [false, true] {
            let mut pages = chunks(4);
            let home = NonNull::new(pages.as_mut_ptr().cast::<u8>()).expect("the pages");
            // SAFETY: the pages are the test's own, written below only through `home`.
            unsafe { home.as_ptr().write_bytes(0x11, len) };
            // SAFETY: the pages live until the end of this round, past the copy.
            let copied = Arc::new(unsafe { copy_of(home, len, Kind::Merges) }.expect("a copy"));
            let used = Used::default();
            if narrowed {
                used.add_ranges(&copied, true, CHUNK.to_u64(), std::iter::once(0..256));
            } else {
                used.add(Some(&copied), true);
            }
            let uses = used.take();
            // The CPU writes a byte of the buffer's before the commit, and the GPU another after.
            // SAFETY: inside the pages.
            unsafe { home.as_ptr().add(CHUNK + 8).write(0x22) };
            let before = codes.map(counted);
            copy_in(&uses).expect("bases");
            // SAFETY: inside the copy.
            unsafe { copied.copy.as_ptr().add(CHUNK + 16).write(0x44) };
            merge_back(&uses, false);
            let compared = if narrowed { 2 * CHUNK } else { 2 * len };
            let rose = [compared.to_u64(), 1, 1];
            assert_eq!(codes.map(counted), [0, 1, 2].map(|i| before[i] + rose[i]));
            ends.push((bytes(home, len), bytes(copied.copy, len)));
            drop(copied);
            drop(pages);
        }
        let mut want = vec![0x11; len];
        want[CHUNK + 8] = 0x22;
        want[CHUNK + 16] = 0x44;
        assert_eq!(ends[0], (want.clone(), want), "a use of every byte");
        assert_eq!(ends[1], ends[0], "a buffer's use, the same bytes");
    }

    /// `refine_writes_with` demotes unwritten copies to read-only without expanding `reads` past
    /// `MAX_RANGES` (so `copy_in` keeps scoped chunks while completion skips `merge_back`), leaves
    /// written copies and `writes_unbound` commits untouched, and `Used::escaped` with
    /// `writes == false` keeps earlier explicit write ranges intact.
    #[test]
    fn refine_writes_demotes_unwritten_blocks_and_preserves_reads() {
        use crate::core::platform::command::EscapedCopies;

        let count = (MAX_RANGES + 2) * 2;
        let len = count * CHUNK;
        let mut p1 = chunks(count);
        let mut p2 = chunks(3);
        let h1 = NonNull::new(p1.as_mut_ptr().cast::<u8>()).expect("p1");
        let h2 = NonNull::new(p2.as_mut_ptr().cast::<u8>()).expect("p2");
        // SAFETY: the pages outlive the copies.
        let c1 = Arc::new(unsafe { copy_of(h1, len, Kind::Merges) }.expect("c1"));
        // SAFETY: the pages outlive the copies.
        let c2 = Arc::new(unsafe { copy_of(h2, 3 * CHUNK, Kind::Merges) }.expect("c2"));

        // 16 disjoint read ranges + 1 disjoint unwritten write range on c1, plus a written range
        // on c2: demoting c1 clears `is_written()` while keeping its `copy_in` chunks scoped
        // (17 chunks, never widened to `Ranges::All`).
        let used = Used::default();
        for i in 0..MAX_RANGES {
            let start = (i * 2 * CHUNK).to_u64();
            used.add_ranges(&c1, false, start, std::iter::once(0..64));
        }
        let extra = (MAX_RANGES * 2 * CHUNK).to_u64();
        used.add_ranges(&c1, true, extra, std::iter::once(0..256));
        used.add_ranges(&c2, true, 0, std::iter::once(0..128));
        let mut uses = used.take();
        refine_writes_with(&mut uses, false, |c| std::ptr::eq(c, Arc::as_ptr(&c2)));
        assert!(!uses[0].is_written());
        assert!(uses[1].is_written());
        assert!(!writes(&uses[..1]));
        assert!(writes(&uses[1..]));
        let c1_chunks: usize = uses[0]
            .reads
            .chunks(&uses[0].writes, len)
            .map(|r| r.len())
            .sum();
        assert_eq!(
            c1_chunks,
            MAX_RANGES + 1,
            "demotion keeps scoped copy_in chunks without overflowing MAX_RANGES"
        );

        // When `writes_unbound` holds, nothing is demoted.
        let used = Used::default();
        used.add_ranges(&c1, true, CHUNK.to_u64(), std::iter::once(0..256));
        let mut uses = used.take();
        refine_writes_with(&mut uses, true, |_| false);
        assert!(uses[0].is_written());
        assert!(writes(&uses));

        // `Used::escaped` with `writes == false` marks escaped copies read-only without clearing
        // an earlier explicit write range on a bound copy.
        let escapes = EscapedCopies::default();
        let c1_any: Arc<dyn std::any::Any + Send + Sync> = c1.clone();
        let c2_any: Arc<dyn std::any::Any + Send + Sync> = c2.clone();
        escapes.add(&c1_any);
        escapes.add(&c2_any);
        let used = Used::default();
        used.add_ranges(&c1, true, 0, std::iter::once(0..64));
        assert_eq!(used.escaped(&escapes, false).len(), 2);
        let uses = used.take();
        let u1 = uses
            .iter()
            .find(|u| Arc::ptr_eq(&u.copied, &c1))
            .expect("c1");
        let u2 = uses
            .iter()
            .find(|u| Arc::ptr_eq(&u.copied, &c2))
            .expect("c2");
        assert_eq!(u1.reads, Ranges::All);
        assert_eq!(u1.writes, Ranges::Known(std::iter::once(0..64).collect()));
        assert!(u1.is_written());
        assert_eq!(u2.reads, Ranges::All);
        assert!(!u2.is_written());
    }

    /// A writable copy's [`Base`] allocates no backing memory at construction or across read-only
    /// commits, allocates on the first writing commit, and keeps untouched chunks ungiven.
    #[test]
    fn lazy_base_allocates_only_on_first_write() -> Result<(), &'static str> {
        let len = 4 * CHUNK;
        let mut pages = chunks(4);
        let home = NonNull::new(pages.as_mut_ptr().cast::<u8>()).ok_or("pages")?;
        // SAFETY: `pages` outlives `copied`.
        let copied = Arc::new(unsafe { copy_of(home, len, Kind::Merges) }.ok_or("copy")?);
        assert_eq!(copied.base.lock().chunks(), 4);
        assert!(
            !copied.base.lock().is_allocated(),
            "base must stay unallocated on construction"
        );
        let used = Used::default();
        used.add(Some(&copied), false);
        copy_in(&used.take()).expect("bases");
        assert!(
            !copied.base.lock().is_allocated(),
            "read-only commits must not allocate base"
        );

        let used = Used::default();
        used.add_ranges(&copied, true, CHUNK.to_u64(), std::iter::once(0..64));
        copy_in(&used.take()).expect("bases");
        {
            let mut base = copied.base.lock();
            assert!(base.is_allocated(), "first write allocates base");
            assert!(base.of(1).is_some(), "written chunk 1 gets a base");
            assert!(base.of(0).is_none(), "untouched chunk 0 has no base");
            assert!(base.of(2).is_none(), "untouched chunk 2 has no base");
        }
        Ok(())
    }

    /// A [`Home::Scattered`] copy reads, diffs, merges back, drops writes, and restores unchanging
    /// pages directly across non-contiguous 4 KiB page buffers in arbitrary order without
    /// remapping them contiguously.
    #[test]
    fn scattered_copy_syncs_merges_drops_and_unchanging() -> Result<(), &'static str> {
        let mut p0 = chunks(1);
        let mut p1 = chunks(1);
        let mut p2 = chunks(1);
        let ptrs = [
            NonNull::new(p2.as_mut_ptr().cast::<u8>()).ok_or("p2")?,
            NonNull::new(p0.as_mut_ptr().cast::<u8>()).ok_or("p0")?,
            NonNull::new(p1.as_mut_ptr().cast::<u8>()).ok_or("p1")?,
        ];
        let len = 3 * CHUNK;

        // 1. Kind::Merges: initial copy, CPU->copy sync, GPU->page merge_back.
        // SAFETY: each page buffer holds `CHUNK` bytes.
        unsafe {
            ptrs[0].as_ptr().write_bytes(0x11, CHUNK);
            ptrs[1].as_ptr().write_bytes(0x22, CHUNK);
            ptrs[2].as_ptr().write_bytes(0x33, CHUNK);
        }
        let memory = vec![0xee_u64; (len + TAIL) / 8].leak();
        let copy = NonNull::new(memory.as_mut_ptr().cast::<u8>()).ok_or("copy")?;
        // SAFETY: `ptrs` outlive `copied`; `copy` holds `len + TAIL` bytes.
        let copied = Arc::new(
            unsafe {
                Copied::new_home(
                    Home::Scattered(ptrs.to_vec().into_boxed_slice()),
                    len,
                    Kind::Merges,
                    (copy, memory.len() * 8, None),
                )
            }
            .ok_or("scattered merges")?,
        );
        assert_eq!(bytes(copied.copy, CHUNK), vec![0x11; CHUNK]);
        // SAFETY: inside `copied.copy`.
        assert_eq!(
            bytes(unsafe { copied.copy.add(CHUNK) }, CHUNK),
            vec![0x22; CHUNK]
        );
        // SAFETY: inside `copied.copy`.
        assert_eq!(
            bytes(unsafe { copied.copy.add(2 * CHUNK) }, CHUNK),
            vec![0x33; CHUNK]
        );

        // SAFETY: inside scattered pages.
        unsafe {
            ptrs[1].as_ptr().add(16).write_bytes(0xaa, 8);
        }
        let used = Used::default();
        used.add(Some(&copied), true);
        let uses = used.take();
        copy_in(&uses).expect("bases");
        // SAFETY: inside `copied.copy`.
        assert_eq!(
            bytes(unsafe { copied.copy.add(CHUNK + 16) }, 8),
            [0xaa; 8],
            "CPU write copied into chunk 1"
        );
        // SAFETY: inside `copied.copy`.
        unsafe {
            copied
                .copy
                .as_ptr()
                .add(2 * CHUNK + 24)
                .write_bytes(0xbb, 8);
        }
        merge_back(&uses, false);
        // SAFETY: inside scattered page 2.
        assert_eq!(
            bytes(unsafe { ptrs[2].add(24) }, 8),
            [0xbb; 8],
            "GPU write merged back to scattered page 2"
        );

        // 2. Kind::Drops: partial chunk sync and whole drop never write back to pages.
        let mem_drops = vec![0_u64; (len + TAIL) / 8].leak();
        let copy_drops = NonNull::new(mem_drops.as_mut_ptr().cast::<u8>()).ok_or("drops")?;
        // SAFETY: `ptrs` outlive `drops`.
        let drops = Arc::new(
            unsafe {
                Copied::new_home(
                    Home::Scattered(ptrs.to_vec().into_boxed_slice()),
                    len,
                    Kind::Drops,
                    (copy_drops, mem_drops.len() * 8, None),
                )
            }
            .ok_or("scattered drops")?,
        );
        // SAFETY: inside scattered page 0 and copy.
        unsafe {
            ptrs[0].as_ptr().add(8).write(0x77);
            drops.copy.as_ptr().add(CHUNK + 8).write(0x99);
        }
        let used = Used::default();
        used.add_ranges(&drops, false, 0, std::iter::once(0..64));
        copy_in(&used.take()).expect("bases");
        // SAFETY: inside `drops.copy`.
        assert_eq!(unsafe { drops.copy.as_ptr().add(8).read() }, 0x77);
        let used = Used::default();
        used.add(Some(&drops), true);
        copy_in(&used.take()).expect("bases");
        // SAFETY: inside `drops.copy` and `ptrs[1]`.
        assert_eq!(unsafe { drops.copy.as_ptr().add(CHUNK + 8).read() }, 0x22);
        assert_eq!(unsafe { ptrs[1].as_ptr().add(8).read() }, 0x22);

        // 3. Kind::Unchanging: initial copy only, restored whole on writing completion.
        let mem_unch = vec![0_u64; (len + TAIL) / 8].leak();
        let copy_unch = NonNull::new(mem_unch.as_mut_ptr().cast::<u8>()).ok_or("unch")?;
        // SAFETY: `ptrs` outlive `unch`.
        let unch = Arc::new(
            unsafe {
                Copied::new_home(
                    Home::Scattered(ptrs.to_vec().into_boxed_slice()),
                    len,
                    Kind::Unchanging {
                        copy_on_write: false,
                    },
                    (copy_unch, mem_unch.len() * 8, None),
                )
            }
            .ok_or("scattered unchanging")?,
        );
        // SAFETY: inside `unch.copy`.
        unsafe { unch.copy.as_ptr().add(2 * CHUNK).write(0x55) };
        let used = Used::default();
        used.add(Some(&unch), true);
        merge_back(&used.take(), false);
        // SAFETY: inside `unch.copy`.
        assert_eq!(unsafe { unch.copy.as_ptr().add(2 * CHUNK).read() }, 0x33);
        Ok(())
    }

    /// The CPU and the GPU change different bytes of one word of a chunk with a base: a commit's copy
    /// in writes the CPU's bytes alone into the copy, whether the GPU's work that wrote there is in
    /// flight, its command buffer went with no merge back, or its merge back was left at a reset; and
    /// a merge back writes the GPU's alone into the pages. A store of the whole word would put the
    /// base's bytes over the other side's.
    #[test]
    fn a_word_both_sides_write_keeps_the_bytes_of_each() -> Result<(), &'static str> {
        let mut pages = chunks(1);
        let home = NonNull::new(pages.as_mut_ptr().cast::<u8>()).ok_or("the pages")?;
        // SAFETY: the pages outlive the copy.
        let copied = Arc::new(unsafe { copy_of(home, CHUNK, Kind::Merges) }.ok_or("a copy")?);
        // A command buffer that can write the copy, or only reads it, counted and copied in as at
        // its commit.
        let commit = |writes: bool| {
            let used = Used::default();
            used.add(Some(&copied), writes);
            let uses = used.take();
            let tracked = InFlightDrops::new(&uses);
            copy_in(&uses).expect("bases");
            (uses, tracked)
        };
        // One case a word: the GPU writes byte 0 of it, then the CPU byte 1.
        let write = |word: usize| {
            // SAFETY: inside the copy and the pages.
            unsafe {
                copied.copy.as_ptr().add(8 * word).write(0xaa);
                home.as_ptr().add(8 * word + 1).write(0xbb);
            }
        };
        let both = |at: NonNull<u8>, word: usize, why: &str| {
            // SAFETY: inside the copy and the pages.
            let held = bytes(unsafe { at.add(8 * word) }, 8);
            assert_eq!(held, [0xaa, 0xbb, 0, 0, 0, 0, 0, 0], "{why}");
        };
        let writer = commit(true);
        write(0);
        drop(commit(false));
        both(copied.copy, 0, "a commit that reads, the writer in flight");
        write(1);
        drop(commit(true));
        both(copied.copy, 1, "a commit that writes, the writer in flight");
        write(2);
        drop(writer);
        let (uses, tracked) = commit(true);
        both(copied.copy, 2, "the writer gone with no merge back");
        write(3);
        merge_back(&uses, true);
        drop(tracked);
        let (uses, tracked) = commit(true);
        both(copied.copy, 3, "the writer's merge back left at a reset");
        write(4);
        merge_back(&uses, false);
        drop(tracked);
        for word in 0..5 {
            both(home, word, "the pages, merged");
        }
        drop(commit(false));
        assert_eq!(bytes(copied.copy, CHUNK), bytes(home, CHUNK), "they agree");
        Ok(())
    }
}
