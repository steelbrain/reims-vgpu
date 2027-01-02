# RFC: lazy MEM_COMMIT for the 1 GiB reims-graphics BAR2 region on Windows

## Problem

On Windows, the 2 GiB single-user QEMU process with reims-vgpu holds 1258 MiB of
private committed memory. A VirtualQueryEx/GetMappedFileNameW breakdown of the
idle process shows:

- MAPPED committed: 2067.7 MiB (2059.2 MiB unnamed shared guest-RAM section + small files)
- PRIVATE committed: 1258.2 MiB
  - 1024.0 MiB in one anonymous RW allocation: the reims-graphics BAR2 `region`
  - ~234 MiB Vulkan/D3D/NVIDIA heaps and QEMU allocations
- IMAGE committed: 389.1 MiB (file-backed QEMU/NVIDIA DLLs, not private commit)
- RESERVE: ~81 GiB virtual, no commit charge

`Region::with_tail` on Windows commits the whole `len` (1 GiB, fixed by the guest
protocol `REGION_SIZE`) up front via `VirtualAlloc`; only the 256 MiB scanouts tail is
reserved lazily. That single 1 GiB private commit is the dominant avoidable host cost
on Windows, independent of guest RAM size.

## Proposal

Could `Region::with_tail` reserve the full 1 GiB with `MEM_RESERVE` and `MEM_COMMIT`
only the ranges actually handed out (plus the fixed control rings/headers prefix),
committing a range on the host before the guest/kext can write to it?

Under WHPX, a guest write to an uncommitted host page is not catchable by a host VEH
(it exits to QEMU as no memory), so host-side lazy commit only works if:

1. `BLOCK_GRANT` is synchronous enough that the host can `MEM_COMMIT` the block range
   before the kext or its process starts writing into it (or there is an existing
   guarantee that the guest does not touch a block before the host has granted it), and
2. the rings/headers are confined to a known pre-committed prefix (or the same
   grant/commit handshake covers them).

If the guest kext allocates blocks itself and can write to a block before the host
processes `BLOCK_GRANT`, lazy commit would race with WHPX and the current full 1 GiB
commit (or placing BAR2 in guest RAM via `RvgGraphicsDeviceConfig::region_memory`, as
VMware does in `7d27d2f`) remains the safe option.

## Question

Is `BLOCK_GRANT` synchronous with respect to first guest access to a newly allocated
block (and are the rings/headers in a pre-committed prefix)? If yes, host-side
`MEM_COMMIT` per granted block (keeping the full 1 GiB address window) would remove
~1 GiB of Windows private commit on every reims-vgpu VM without changing
`REGION_SIZE`, `max-ram-below-4g` or guest code.
