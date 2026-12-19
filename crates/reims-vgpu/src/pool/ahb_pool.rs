//! Experimental, opt-in `AHardwareBuffer`-backed backing pool for Android GPUs that expose
//! `VK_ANDROID_external_memory_android_hardware_buffer` with `HOST_VISIBLE | HOST_COHERENT`
//! `AHARDWAREBUFFER_FORMAT_BLOB` memory (e.g. Qualcomm Adreno 825, where both
//! `VK_EXT_external_memory_host` and `VK_EXT_external_memory_dma_buf` are absent).
//!
//! Designed to pair with `metal2vulkan-runtime`'s `Device::import_android_hardware_buffer`
//! (steelbrain/metal2vulkan#79). Until that API is pinned in `Cargo.toml` and verified
//! end-to-end on Android hardware, this module stays strictly opt-in (`AhbPoolConfig::enabled`)
//! and never alters the default `copied.rs` fallback path.

use std::collections::{BTreeMap, VecDeque};

use parking_lot::Mutex;

/// Minimum allocation granule for pooled `AHardwareBuffer` blobs (64 KiB, matching
/// `reims-vgpu`'s pool block alignment).
pub(crate) const AHB_GRANULE: u64 = 64 << 10;

/// Maximum single pooled block size (64 MiB). Larger requests fall back to `copied.rs`.
pub(crate) const AHB_MAX_BLOCK: u64 = 64 << 20;

/// Default total memory budget for pooled (live + idle) `AHardwareBuffer` blocks (256 MiB).
pub(crate) const AHB_DEFAULT_BUDGET_BYTES: u64 = 256 << 20;

/// Default idle byte cap kept for reuse before trimming under normal operation (64 MiB).
pub(crate) const AHB_DEFAULT_IDLE_CAP_BYTES: u64 = 64 << 20;

/// Configuration for [`AhbPool`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct AhbPoolConfig {
    /// Explicit opt-in gate. Defaults to `false` so existing GPU paths stay unchanged.
    pub(crate) enabled: bool,
    /// Hard cap on total live + idle bytes tracked by the pool.
    pub(crate) budget_bytes: u64,
    /// Initial/maximum idle bytes retained for reuse before oldest entries are evicted.
    pub(crate) idle_cap_bytes: u64,
    /// Maximum idle entries kept per power-of-two size class.
    pub(crate) max_idle_per_class: usize,
}

/// Environment variable enabling the experimental `AHardwareBuffer` pool (strict opt-in).
pub(crate) const AHB_ENABLE_ENV: &str = "REIMS_VGPU_AHB_ZEROCOPY";

impl Default for AhbPoolConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            budget_bytes: AHB_DEFAULT_BUDGET_BYTES,
            idle_cap_bytes: AHB_DEFAULT_IDLE_CAP_BYTES,
            max_idle_per_class: 8,
        }
    }
}

impl AhbPoolConfig {
    /// Builds a configuration gated on `REIMS_VGPU_AHB_ZEROCOPY=1` (defaults to disabled).
    pub(crate) fn from_env() -> Self {
        let enabled = std::env::var(AHB_ENABLE_ENV).is_ok_and(|v| v == "1");
        Self {
            enabled,
            ..Self::default()
        }
    }
}

/// Snapshot of [`AhbPool`] accounting counters for telemetry and tests.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct AhbPoolStats {
    /// Allocations served by reusing an idle pooled block.
    pub(crate) hits: u64,
    /// Allocations satisfied by creating a new backend block.
    pub(crate) misses: u64,
    /// Backend AHB allocation + Vulkan import operations that succeeded.
    pub(crate) imports_ok: u64,
    /// Backend AHB allocation + Vulkan import operations that failed.
    pub(crate) imports_failed: u64,
    /// Requests that fell back to `copied.rs` (disabled, oversize, over budget, or backend error).
    pub(crate) fallbacks: u64,
    /// Idle blocks evicted due to idle cap, per-class cap, or explicit memory pressure trim.
    pub(crate) evicted: u64,
    /// Bytes currently held by live (checked-out) blocks.
    pub(crate) live_bytes: u64,
    /// Bytes currently held by idle (reusable) blocks.
    pub(crate) idle_bytes: u64,
    /// High-water mark of `live_bytes + idle_bytes` observed by the pool.
    pub(crate) peak_bytes: u64,
    /// Cumulative bytes served via zero-copy AHB backing without CPU staging copies.
    pub(crate) avoided_copy_bytes: u64,
    /// Total CPU/GPU synchronization latency recorded (nanoseconds).
    pub(crate) sync_ns_total: u64,
    /// Longest single CPU/GPU synchronization latency recorded (nanoseconds).
    pub(crate) sync_ns_max: u64,
    /// Number of CPU/GPU synchronization latency samples recorded.
    pub(crate) sync_count: u64,
    /// Current adaptive idle cap in bytes (bounded by `budget_bytes`).
    pub(crate) current_idle_cap_bytes: u64,
    /// Number of times a ghost-hit miss grew the adaptive idle cap.
    pub(crate) cap_grows: u64,
}

impl AhbPoolStats {
    /// Fraction of successful acquires satisfied from the idle pool (`0.0` if none yet).
    pub(crate) fn reuse_rate(&self) -> f64 {
        let total = self.hits.saturating_add(self.misses);
        if total == 0 {
            0.0
        } else {
            self.hits as f64 / total as f64
        }
    }

    /// Formats a structured telemetry line matching `reims-vgpu`'s `rt-diag` conventions.
    /// `avoided_copy_bytes` reports strictly bypassed CPU staging copies (never GPU copies).
    pub(crate) fn summary_line(&self) -> String {
        format!(
            "ahb-imports-ok {} ahb-imports-failed {} ahb-pool-hits {} ahb-pool-misses {} \
             ahb-pool-reuse-pct {:.1} ahb-fallbacks {} ahb-evicted {} ahb-peak-bytes {} \
             ahb-idle-cap-bytes {} ahb-cap-grows {} ahb-avoided-staging-bytes {} \
             ahb-sync-count {} ahb-sync-ns-total {} ahb-sync-ns-max {}",
            self.imports_ok,
            self.imports_failed,
            self.hits,
            self.misses,
            self.reuse_rate() * 100.0,
            self.fallbacks,
            self.evicted,
            self.peak_bytes,
            self.current_idle_cap_bytes,
            self.cap_grows,
            self.avoided_copy_bytes,
            self.sync_count,
            self.sync_ns_total,
            self.sync_ns_max,
        )
    }
}

/// Why [`AhbPool::acquire`] did not return a pooled block and the caller should fall back to
/// `copied.rs`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AhbFallback {
    /// The experimental pool is disabled (`AhbPoolConfig::enabled == false`).
    Disabled,
    /// Requested length is zero or exceeds [`AHB_MAX_BLOCK`].
    InvalidSize,
    /// Serving the request would exceed [`AhbPoolConfig::budget_bytes`].
    OverBudget,
    /// The platform backend refused allocation or Vulkan import.
    BackendRefused,
}

/// Backend operations implemented by Android's `AHardwareBuffer` + `Device::import_android_hardware_buffer`
/// (or a fake backend in host unit tests).
pub(crate) trait AhbBackend {
    /// Opaque handle holding the acquired `AHardwareBuffer` and its imported `rt::Block`.
    type Handle;

    /// Allocates and imports a zero-copy block of `size` bytes (rounded to a power-of-two class >=
    /// [`AHB_GRANULE`]). Returns `None` if unsupported or refused so the caller falls back safely.
    fn allocate(&mut self, size: u64) -> Option<Self::Handle>;

    /// Destroys a previously allocated handle after all GPU work referencing it has retired.
    fn destroy(&mut self, handle: Self::Handle);
}

/// A checked-out pooled block together with its rounded size class.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct PooledAhb<H> {
    /// Rounded size class in bytes.
    pub(crate) class_bytes: u64,
    /// Backend handle owned by the caller until returned via [`AhbPool::release`].
    pub(crate) handle: H,
}

/// Rounds `len` up to the smallest power-of-two size class at least [`AHB_GRANULE`], or returns
/// `None` if `len == 0` or exceeds [`AHB_MAX_BLOCK`].
pub(crate) fn size_class(len: u64) -> Option<u64> {
    if len == 0 || len > AHB_MAX_BLOCK {
        return None;
    }
    let clamped = len.max(AHB_GRANULE);
    clamped.checked_next_power_of_two().filter(|&s| s <= AHB_MAX_BLOCK)
}

/// How many recent pool operations a recently evicted size class stays in the ghost table to
/// detect thrashing and grow the adaptive idle cap toward the live working set.
const GHOST_WINDOW: u64 = 64;

struct IdleEntry<H> {
    handle: H,
    last_used: u64,
}

struct Inner<H> {
    config: AhbPoolConfig,
    idle: BTreeMap<u64, VecDeque<IdleEntry<H>>>,
    ghost_evicted_at: BTreeMap<u64, u64>,
    current_idle_cap_bytes: u64,
    next_seq: u64,
    stats: AhbPoolStats,
}

impl<H> Inner<H> {
    fn evict_one_oldest(&mut self, backend: &mut impl AhbBackend<Handle = H>) -> bool {
        // Evict the genuinely least-recently-used idle block across all size classes (at most
        // 11 power-of-two classes between 64 KiB and 64 MiB), avoiding thrashing small hot
        // classes as happens when iterating `BTreeMap` in ascending key order.
        let victim_class = self
            .idle
            .iter()
            .filter_map(|(&class, queue)| queue.front().map(|e| (e.last_used, class)))
            .min_by_key(|&(seq, _)| seq)
            .map(|(_, class)| class);
        let Some(class) = victim_class else {
            return false;
        };
        let Some(queue) = self.idle.get_mut(&class) else {
            return false;
        };
        let Some(entry) = queue.pop_front() else {
            return false;
        };
        if queue.is_empty() {
            self.idle.remove(&class);
        }
        let seq = self.next_seq;
        self.next_seq = self.next_seq.saturating_add(1);
        self.ghost_evicted_at.insert(class, seq);
        self.stats.idle_bytes = self.stats.idle_bytes.saturating_sub(class);
        self.stats.evicted = self.stats.evicted.saturating_add(1);
        backend.destroy(entry.handle);
        true
    }

    fn trim_to_idle_cap(&mut self, backend: &mut impl AhbBackend<Handle = H>, cap: u64) {
        while self.stats.idle_bytes > cap {
            if !self.evict_one_oldest(backend) {
                break;
            }
        }
    }
}

/// Thread-safe, budget-enforcing pool of reusable `AHardwareBuffer` backing blocks.
pub(crate) struct AhbPool<H> {
    inner: Mutex<Inner<H>>,
}

impl<H> AhbPool<H> {
    /// Creates an empty pool with `config`.
    pub(crate) fn new(config: AhbPoolConfig) -> Self {
        let initial_cap = config.idle_cap_bytes.min(config.budget_bytes);
        Self {
            inner: Mutex::new(Inner {
                config,
                idle: BTreeMap::new(),
                ghost_evicted_at: BTreeMap::new(),
                current_idle_cap_bytes: initial_cap,
                next_seq: 0,
                stats: AhbPoolStats {
                    current_idle_cap_bytes: initial_cap,
                    ..AhbPoolStats::default()
                },
            }),
        }
    }

    /// Acquires a block holding at least `len` bytes, reusing an idle block from the same size
    /// class when available. Returns [`Err(AhbFallback)`] when the caller should fall back to
    /// `copied.rs`.
    pub(crate) fn acquire(
        &self,
        backend: &mut impl AhbBackend<Handle = H>,
        len: u64,
    ) -> Result<PooledAhb<H>, AhbFallback> {
        let mut inner = self.inner.lock();
        if !inner.config.enabled {
            inner.stats.fallbacks = inner.stats.fallbacks.saturating_add(1);
            return Err(AhbFallback::Disabled);
        }
        let Some(class) = size_class(len) else {
            inner.stats.fallbacks = inner.stats.fallbacks.saturating_add(1);
            return Err(AhbFallback::InvalidSize);
        };
        if let Some(queue) = inner.idle.get_mut(&class)
            && let Some(entry) = queue.pop_front()
        {
            if queue.is_empty() {
                inner.idle.remove(&class);
            }
            inner.stats.idle_bytes = inner.stats.idle_bytes.saturating_sub(class);
            inner.stats.live_bytes = inner.stats.live_bytes.saturating_add(class);
            inner.stats.hits = inner.stats.hits.saturating_add(1);
            return Ok(PooledAhb {
                class_bytes: class,
                handle: entry.handle,
            });
        }
        while inner.stats.live_bytes.saturating_add(inner.stats.idle_bytes).saturating_add(class)
            > inner.config.budget_bytes
        {
            if !inner.evict_one_oldest(backend) {
                inner.stats.fallbacks = inner.stats.fallbacks.saturating_add(1);
                return Err(AhbFallback::OverBudget);
            }
        }
        // Ghost-hit detection: if a class was recently evicted and immediately requested again,
        // adaptively grow the idle cap (bounded by `budget_bytes`) to fit the active working set.
        if let Some(evicted_seq) = inner.ghost_evicted_at.remove(&class)
            && inner.next_seq.saturating_sub(evicted_seq) <= GHOST_WINDOW
            && inner.current_idle_cap_bytes < inner.config.budget_bytes
        {
            let grown = inner
                .current_idle_cap_bytes
                .saturating_add(class)
                .min(inner.config.budget_bytes);
            if grown > inner.current_idle_cap_bytes {
                inner.current_idle_cap_bytes = grown;
                inner.stats.current_idle_cap_bytes = grown;
                inner.stats.cap_grows = inner.stats.cap_grows.saturating_add(1);
            }
        }
        let Some(handle) = backend.allocate(class) else {
            inner.stats.imports_failed = inner.stats.imports_failed.saturating_add(1);
            inner.stats.fallbacks = inner.stats.fallbacks.saturating_add(1);
            return Err(AhbFallback::BackendRefused);
        };
        inner.stats.imports_ok = inner.stats.imports_ok.saturating_add(1);
        inner.stats.live_bytes = inner.stats.live_bytes.saturating_add(class);
        let total = inner.stats.live_bytes.saturating_add(inner.stats.idle_bytes);
        if total > inner.stats.peak_bytes {
            inner.stats.peak_bytes = total;
        }
        inner.stats.misses = inner.stats.misses.saturating_add(1);
        Ok(PooledAhb {
            class_bytes: class,
            handle,
        })
    }

    /// Returns a retired block to the pool for reuse (or destroys it if the idle cap or per-class
    /// cap would be exceeded). Callers must invoke this only after all GPU commands referencing the
    /// block have completed (deferred release).
    pub(crate) fn release(&self, backend: &mut impl AhbBackend<Handle = H>, block: PooledAhb<H>) {
        let mut inner = self.inner.lock();
        let class = block.class_bytes;
        inner.stats.live_bytes = inner.stats.live_bytes.saturating_sub(class);
        let class_len = inner.idle.get(&class).map_or(0, VecDeque::len);
        if !inner.config.enabled
            || class_len >= inner.config.max_idle_per_class
            || class > inner.current_idle_cap_bytes
        {
            if inner.config.enabled && class > inner.current_idle_cap_bytes {
                let seq = inner.next_seq;
                inner.next_seq = inner.next_seq.saturating_add(1);
                inner.ghost_evicted_at.insert(class, seq);
            }
            inner.stats.evicted = inner.stats.evicted.saturating_add(1);
            backend.destroy(block.handle);
            return;
        }
        let last_used = inner.next_seq;
        inner.next_seq = inner.next_seq.saturating_add(1);
        inner
            .idle
            .entry(class)
            .or_default()
            .push_back(IdleEntry {
                handle: block.handle,
                last_used,
            });
        inner.stats.idle_bytes = inner.stats.idle_bytes.saturating_add(class);
        let cap = inner.current_idle_cap_bytes;
        inner.trim_to_idle_cap(backend, cap);
    }

    /// Drops idle blocks down to `target_idle_bytes` in response to memory pressure and lowers
    /// the adaptive idle cap to match so the pool does not immediately re-expand under pressure.
    pub(crate) fn trim(&self, backend: &mut impl AhbBackend<Handle = H>, target_idle_bytes: u64) {
        let mut inner = self.inner.lock();
        let clamped = target_idle_bytes.min(inner.config.budget_bytes);
        inner.current_idle_cap_bytes = clamped;
        inner.stats.current_idle_cap_bytes = clamped;
        inner.trim_to_idle_cap(backend, clamped);
    }

    /// Drops all idle blocks (e.g. on device teardown or critical memory pressure).
    pub(crate) fn drain(&self, backend: &mut impl AhbBackend<Handle = H>) {
        self.trim(backend, 0);
    }

    /// Records `bytes` served through zero-copy AHB backing without a CPU staging copy.
    pub(crate) fn record_avoided_copy(&self, bytes: u64) {
        let mut inner = self.inner.lock();
        inner.stats.avoided_copy_bytes = inner.stats.avoided_copy_bytes.saturating_add(bytes);
    }

    /// Records a CPU/GPU synchronization wait of `ns` nanoseconds.
    pub(crate) fn record_sync_ns(&self, ns: u64) {
        let mut inner = self.inner.lock();
        inner.stats.sync_count = inner.stats.sync_count.saturating_add(1);
        inner.stats.sync_ns_total = inner.stats.sync_ns_total.saturating_add(ns);
        if ns > inner.stats.sync_ns_max {
            inner.stats.sync_ns_max = ns;
        }
    }

    /// Returns a snapshot of pool statistics.
    pub(crate) fn stats(&self) -> AhbPoolStats {
        self.inner.lock().stats
    }
}

/// Experimental Android `AHardwareBuffer` backend wired to `metal2vulkan-runtime`'s
/// `Device::import_android_hardware_buffer` (steelbrain/metal2vulkan#79).
#[cfg(target_os = "android")]
pub(crate) mod android {
    use std::ffi::c_void;
    use std::ptr::NonNull;
    use std::sync::Arc;

    use metal2vulkan_runtime as rt;

    use super::AhbBackend;

    const AHARDWAREBUFFER_FORMAT_BLOB: u32 = 0x21;
    const AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN: u64 = 0x3;
    const AHARDWAREBUFFER_USAGE_CPU_WRITE_OFTEN: u64 = 0x3 << 4;
    const AHARDWAREBUFFER_USAGE_GPU_DATA_BUFFER: u64 = 1 << 24;

    #[repr(C)]
    struct AHardwareBufferDesc {
        width: u32,
        height: u32,
        layers: u32,
        format: u32,
        usage: u64,
        stride: u32,
        rfu0: u32,
        rfu1: u64,
    }

    #[link(name = "android")]
    unsafe extern "C" {
        fn AHardwareBuffer_allocate(
            desc: *const AHardwareBufferDesc,
            out_buffer: *mut *mut c_void,
        ) -> i32;
        fn AHardwareBuffer_acquire(buffer: *mut c_void);
        fn AHardwareBuffer_release(buffer: *mut c_void);
    }

    /// Wrapper allowing deferred `AHardwareBuffer_release` on `rt`'s retirement thread.
    struct SendAhb(NonNull<c_void>);

    // SAFETY: `AHardwareBuffer` is internally refcounted and thread-safe for `release`.
    unsafe impl Send for SendAhb {}

    impl Drop for SendAhb {
        fn drop(&mut self) {
            // SAFETY: paired with the `AHardwareBuffer_acquire` / `allocate` refcount held for
            // the runtime block's lifetime.
            unsafe { AHardwareBuffer_release(self.0.as_ptr()) };
        }
    }

    /// A live `AHardwareBuffer` paired with its imported `metal2vulkan-runtime` block.
    /// The runtime block's deferred release closure holds the final `AHardwareBuffer` reference
    /// so the backing memory is never freed while GPU commands referencing it are in flight.
    pub(crate) struct AndroidAhbHandle {
        /// Imported runtime block (Shared, coherent, dedicated).
        pub(crate) block: rt::Block,
        /// Vulkan memory type index chosen during import.
        pub(crate) memory_type: u32,
        /// Raw `AHardwareBuffer*` pointer for lock/unlock operations while live.
        pub(crate) raw: NonNull<c_void>,
    }

    // SAFETY: `AHardwareBuffer*` and `rt::Block` are thread-safe to transfer between threads.
    unsafe impl Send for AndroidAhbHandle {}

    /// Backend that allocates `AHARDWAREBUFFER_FORMAT_BLOB` buffers and imports them via
    /// `Device::import_android_hardware_buffer`.
    pub(crate) struct AndroidAhbBackend {
        device: Arc<rt::Device>,
    }

    impl AndroidAhbBackend {
        /// Creates a backend bound to `device`.
        pub(crate) fn new(device: Arc<rt::Device>) -> Self {
            Self { device }
        }
    }

    impl AhbBackend for AndroidAhbBackend {
        type Handle = AndroidAhbHandle;

        fn allocate(&mut self, size: u64) -> Option<Self::Handle> {
            let width = u32::try_from(size).ok()?;
            let desc = AHardwareBufferDesc {
                width,
                height: 1,
                layers: 1,
                format: AHARDWAREBUFFER_FORMAT_BLOB,
                usage: AHARDWAREBUFFER_USAGE_CPU_READ_OFTEN
                    | AHARDWAREBUFFER_USAGE_CPU_WRITE_OFTEN
                    | AHARDWAREBUFFER_USAGE_GPU_DATA_BUFFER,
                stride: 0,
                rfu0: 0,
                rfu1: 0,
            };
            let mut out: *mut c_void = std::ptr::null_mut();
            // SAFETY: `desc` is initialized and `out` is a valid out-pointer.
            let rc = unsafe { AHardwareBuffer_allocate(&desc, &mut out) };
            if rc != 0 {
                return None;
            }
            let raw = NonNull::new(out)?;
            // Acquire a second reference so `SendAhb` keeps `raw` alive until `rt`'s deferred
            // release runs after GPU retirement, while `AndroidAhbHandle::raw` stays valid.
            // SAFETY: `raw` is a valid newly allocated `AHardwareBuffer`.
            unsafe { AHardwareBuffer_acquire(raw.as_ptr()) };
            let release_guard = SendAhb(raw);
            let release = Box::new(move || {
                drop(release_guard);
            });
            // SAFETY: `raw` is live with `size` bytes, and `release` retains its refcount until
            // all referencing GPU command buffers retire.
            let imported = unsafe {
                self.device.import_android_hardware_buffer(
                    raw.cast(),
                    size,
                    Some(release),
                )
            };
            match imported {
                Ok((block, memory_type)) => Some(AndroidAhbHandle {
                    block,
                    memory_type,
                    raw,
                }),
                Err(_) => {
                    // Release our caller reference on import failure; `release` was dropped on
                    // error (releasing the acquired guard).
                    // SAFETY: `raw` is valid and owned by this function.
                    unsafe { AHardwareBuffer_release(raw.as_ptr()) };
                    None
                }
            }
        }

        fn destroy(&mut self, handle: Self::Handle) {
            let _ = self.device.release_block(handle.block);
            // SAFETY: matches the initial `AHardwareBuffer_allocate` refcount; the runtime
            // block's deferred release holds the second refcount until GPU retirement.
            unsafe { AHardwareBuffer_release(handle.raw.as_ptr()) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Default)]
    struct FakeBackend {
        next_id: u64,
        allocated: Vec<(u64, u64)>,
        destroyed: Vec<u64>,
        refuse: bool,
    }

    impl AhbBackend for FakeBackend {
        type Handle = u64;

        fn allocate(&mut self, size: u64) -> Option<u64> {
            if self.refuse {
                return None;
            }
            let id = self.next_id;
            self.next_id += 1;
            self.allocated.push((id, size));
            Some(id)
        }

        fn destroy(&mut self, handle: u64) {
            self.destroyed.push(handle);
        }
    }

    #[test]
    fn disabled_pool_always_falls_back_to_copied() {
        let pool = AhbPool::new(AhbPoolConfig::default());
        let mut backend = FakeBackend::default();
        assert_eq!(pool.acquire(&mut backend, AHB_GRANULE), Err(AhbFallback::Disabled));
        assert!(backend.allocated.is_empty());
        assert_eq!(pool.stats().fallbacks, 1);
    }

    #[test]
    fn size_classes_round_up_and_reject_invalid_sizes() {
        assert_eq!(size_class(0), None);
        assert_eq!(size_class(1), Some(AHB_GRANULE));
        assert_eq!(size_class(AHB_GRANULE), Some(AHB_GRANULE));
        assert_eq!(size_class(AHB_GRANULE + 1), Some(AHB_GRANULE * 2));
        assert_eq!(size_class(1 << 20), Some(1 << 20));
        assert_eq!(size_class(AHB_MAX_BLOCK), Some(AHB_MAX_BLOCK));
        assert_eq!(size_class(AHB_MAX_BLOCK + 1), None);
    }

    #[test]
    fn acquire_release_reuses_same_size_class_and_evicts_on_pressure() {
        let cfg = AhbPoolConfig {
            enabled: true,
            budget_bytes: 2 << 20,
            idle_cap_bytes: 1 << 20,
            max_idle_per_class: 2,
        };
        let pool = AhbPool::new(cfg);
        let mut backend = FakeBackend::default();

        let b1 = pool.acquire(&mut backend, 1 << 20).expect("first alloc");
        assert_eq!(b1.class_bytes, 1 << 20);
        pool.release(&mut backend, b1);
        let b2 = pool.acquire(&mut backend, 700 << 10).expect("reused");
        assert_eq!(b2.handle, 0);
        assert_eq!(pool.stats().hits, 1);
        assert_eq!(pool.stats().misses, 1);

        // Second live 1 MiB fits exactly in the 2 MiB budget.
        let b3 = pool.acquire(&mut backend, 1 << 20).expect("second alloc");
        // Third 1 MiB exceeds budget with no idle block to evict -> safe fallback.
        assert_eq!(pool.acquire(&mut backend, 1 << 20), Err(AhbFallback::OverBudget));

        // Returning both keeps 1 MiB idle and evicts the other to honor idle_cap_bytes.
        pool.release(&mut backend, b2);
        pool.release(&mut backend, b3);
        assert_eq!(pool.stats().idle_bytes, 1 << 20);
        assert_eq!(pool.stats().evicted, 1);
        assert_eq!(backend.destroyed.len(), 1);

        // Pressure trim drains remaining idle block.
        pool.drain(&mut backend);
        assert_eq!(pool.stats().idle_bytes, 0);
        assert_eq!(backend.destroyed.len(), 2);
    }

    #[test]
    fn backend_refusal_falls_back_safely_without_leaking_budget() {
        let cfg = AhbPoolConfig {
            enabled: true,
            budget_bytes: 1 << 20,
            idle_cap_bytes: 1 << 20,
            max_idle_per_class: 2,
        };
        let pool = AhbPool::new(cfg);
        let mut backend = FakeBackend {
            refuse: true,
            ..FakeBackend::default()
        };
        assert_eq!(pool.acquire(&mut backend, 64 << 10), Err(AhbFallback::BackendRefused));
        assert_eq!(pool.stats().live_bytes, 0);
        assert_eq!(pool.stats().imports_failed, 1);
        assert_eq!(pool.stats().imports_ok, 0);
        assert_eq!(pool.stats().fallbacks, 1);
    }

    #[test]
    fn diagnostic_counters_track_peak_reuse_avoided_copy_and_sync_latency() {
        let cfg = AhbPoolConfig {
            enabled: true,
            budget_bytes: 4 << 20,
            idle_cap_bytes: 2 << 20,
            max_idle_per_class: 4,
        };
        let pool = AhbPool::new(cfg);
        let mut backend = FakeBackend::default();

        let b1 = pool.acquire(&mut backend, 1 << 20).expect("alloc 1");
        let b2 = pool.acquire(&mut backend, 1 << 20).expect("alloc 2");
        pool.record_avoided_copy(1 << 20);
        pool.record_avoided_copy(512 << 10);
        pool.record_sync_ns(120_000);
        pool.record_sync_ns(450_000);
        pool.release(&mut backend, b1);
        let b3 = pool.acquire(&mut backend, 1 << 20).expect("reused");
        pool.release(&mut backend, b2);
        pool.release(&mut backend, b3);

        let s = pool.stats();
        assert_eq!(s.imports_ok, 2);
        assert_eq!(s.imports_failed, 0);
        assert_eq!(s.hits, 1);
        assert_eq!(s.misses, 2);
        assert_eq!(s.peak_bytes, 2 << 20);
        assert_eq!(s.avoided_copy_bytes, (1 << 20) + (512 << 10));
        assert_eq!(s.sync_count, 2);
        assert_eq!(s.sync_ns_total, 570_000);
        assert_eq!(s.sync_ns_max, 450_000);
        assert!((s.reuse_rate() - (1.0 / 3.0)).abs() < 1e-9);
    }

    #[test]
    fn adaptive_idle_cap_grows_on_ghost_hit_and_shrinks_on_trim() {
        let cfg = AhbPoolConfig {
            enabled: true,
            budget_bytes: 8 << 20,
            idle_cap_bytes: 1 << 20,
            max_idle_per_class: 4,
        };
        let pool = AhbPool::new(cfg);
        let mut backend = FakeBackend::default();

        // Fill and evict 1 MiB to record a ghost entry.
        let a1 = pool.acquire(&mut backend, 1 << 20).expect("a1");
        let b1 = pool.acquire(&mut backend, 2 << 20).expect("b1");
        pool.release(&mut backend, a1);
        // Releasing 2 MiB exceeds initial 1 MiB idle cap -> evicts 2 MiB into ghost table.
        pool.release(&mut backend, b1);
        assert_eq!(pool.stats().evicted, 1);

        // Re-acquiring 2 MiB hits the ghost table and grows the adaptive idle cap.
        let b2 = pool.acquire(&mut backend, 2 << 20).expect("b2");
        assert_eq!(pool.stats().cap_grows, 1);
        assert_eq!(pool.stats().current_idle_cap_bytes, 3 << 20);
        pool.release(&mut backend, b2);
        assert_eq!(pool.stats().idle_bytes, 3 << 20);

        // Pressure trim clamps the adaptive cap back down immediately (true-LRU evicts the
        // oldest 1 MiB first, then 2 MiB so idle_bytes <= 1 MiB).
        pool.trim(&mut backend, 1 << 20);
        assert_eq!(pool.stats().current_idle_cap_bytes, 1 << 20);
        assert_eq!(pool.stats().idle_bytes, 0);
    }

    #[test]
    fn env_config_defaults_disabled_and_summary_formats_counters() {
        let cfg = AhbPoolConfig::default();
        assert!(!cfg.enabled);
        let pool = AhbPool::new(cfg);
        let mut backend = FakeBackend::default();
        let _ = pool.acquire(&mut backend, 64 << 10);
        let line = pool.stats().summary_line();
        assert!(line.contains("ahb-fallbacks 1"));
        assert!(line.contains("ahb-avoided-staging-bytes 0"));
        assert!(line.contains("ahb-imports-ok 0"));
    }
}
