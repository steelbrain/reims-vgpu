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
    /// Maximum idle bytes retained for reuse before oldest entries are evicted.
    pub(crate) idle_cap_bytes: u64,
    /// Maximum idle entries kept per power-of-two size class.
    pub(crate) max_idle_per_class: usize,
}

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

/// Snapshot of [`AhbPool`] accounting counters for telemetry and tests.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct AhbPoolStats {
    /// Allocations served by reusing an idle pooled block.
    pub(crate) hits: u64,
    /// Allocations satisfied by creating a new backend block.
    pub(crate) misses: u64,
    /// Requests that fell back to `copied.rs` (disabled, oversize, over budget, or backend error).
    pub(crate) fallbacks: u64,
    /// Idle blocks evicted due to idle cap, per-class cap, or explicit memory pressure trim.
    pub(crate) evicted: u64,
    /// Bytes currently held by live (checked-out) blocks.
    pub(crate) live_bytes: u64,
    /// Bytes currently held by idle (reusable) blocks.
    pub(crate) idle_bytes: u64,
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

struct Inner<H> {
    config: AhbPoolConfig,
    idle: BTreeMap<u64, VecDeque<H>>,
    stats: AhbPoolStats,
}

impl<H> Inner<H> {
    fn evict_one_oldest(&mut self, backend: &mut impl AhbBackend<Handle = H>) -> bool {
        let victim_class = self
            .idle
            .iter()
            .find(|(_, queue)| !queue.is_empty())
            .map(|(&class, _)| class);
        let Some(class) = victim_class else {
            return false;
        };
        let Some(queue) = self.idle.get_mut(&class) else {
            return false;
        };
        let Some(handle) = queue.pop_front() else {
            return false;
        };
        if queue.is_empty() {
            self.idle.remove(&class);
        }
        self.stats.idle_bytes = self.stats.idle_bytes.saturating_sub(class);
        self.stats.evicted = self.stats.evicted.saturating_add(1);
        backend.destroy(handle);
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
        Self {
            inner: Mutex::new(Inner {
                config,
                idle: BTreeMap::new(),
                stats: AhbPoolStats::default(),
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
            && let Some(handle) = queue.pop_front()
        {
            if queue.is_empty() {
                inner.idle.remove(&class);
            }
            inner.stats.idle_bytes = inner.stats.idle_bytes.saturating_sub(class);
            inner.stats.live_bytes = inner.stats.live_bytes.saturating_add(class);
            inner.stats.hits = inner.stats.hits.saturating_add(1);
            return Ok(PooledAhb {
                class_bytes: class,
                handle,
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
        let Some(handle) = backend.allocate(class) else {
            inner.stats.fallbacks = inner.stats.fallbacks.saturating_add(1);
            return Err(AhbFallback::BackendRefused);
        };
        inner.stats.live_bytes = inner.stats.live_bytes.saturating_add(class);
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
            || class > inner.config.idle_cap_bytes
        {
            inner.stats.evicted = inner.stats.evicted.saturating_add(1);
            backend.destroy(block.handle);
            return;
        }
        inner.idle.entry(class).or_default().push_back(block.handle);
        inner.stats.idle_bytes = inner.stats.idle_bytes.saturating_add(class);
        let cap = inner.config.idle_cap_bytes;
        inner.trim_to_idle_cap(backend, cap);
    }

    /// Drops idle blocks down to `target_idle_bytes` in response to memory pressure.
    pub(crate) fn trim(&self, backend: &mut impl AhbBackend<Handle = H>, target_idle_bytes: u64) {
        let mut inner = self.inner.lock();
        inner.trim_to_idle_cap(backend, target_idle_bytes);
    }

    /// Drops all idle blocks (e.g. on device teardown or critical memory pressure).
    pub(crate) fn drain(&self, backend: &mut impl AhbBackend<Handle = H>) {
        self.trim(backend, 0);
    }

    /// Returns a snapshot of pool statistics.
    pub(crate) fn stats(&self) -> AhbPoolStats {
        self.inner.lock().stats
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
        assert_eq!(pool.stats().fallbacks, 1);
    }
}
