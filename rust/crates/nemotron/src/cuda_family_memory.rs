//! Family-aware checkpoint and stream admission; rank coordination runs before the host admits any stream.
//!
//! Port of `zig/src/native/cuda_family_memory.zig` (226 lines): the CUDA
//! family-level pool decision, weight sizing hooks and small family policy
//! helpers. The device context is a trait so host-only tests supply fixtures.

use crate::cuda_memory::{self as budget, HostProbes, MemInfo, Pool, PoolContext};
use tensorfold_engine::open::Open;

/// Why family memory admission refused (upstream's error names).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    WeightSizeOverflow,
    Other(String),
}

impl Error {
    pub fn name(&self) -> &str {
        match self {
            Error::WeightSizeOverflow => "WeightSizeOverflow",
            Error::Other(s) => s,
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::error::Error for Error {}

/// The family hooks (`@hasDecl(F, ...)` in upstream) used by memory admission.
pub trait FamilyMemory {
    fn text_weight_bytes(_dir: &std::path::Path) -> Option<Result<Option<u64>, String>> {
        None
    }

    fn tensor_weight_bytes(
        _dir: &std::path::Path,
        _vision: bool,
    ) -> Option<Result<u64, String>> {
        None
    }

    fn placement_weight_bytes(
        _dir: &std::path::Path,
        _tp: u32,
        _rank: u32,
        _drafts: bool,
    ) -> Option<Result<u64, String>> {
        None
    }

    fn weight_share(
        _dir: &std::path::Path,
        _whole: u64,
        _drafts: bool,
        _rank: u32,
        _tp: u32,
    ) -> Option<Result<u64, String>> {
        None
    }

    fn adapter_weight_bytes(_o: &Open<'_>) -> Option<Result<u64, String>> {
        None
    }

    fn vision_bytes(
        _dir: &std::path::Path,
        _rank: u32,
        _tp: u32,
    ) -> Option<Result<u64, String>> {
        None
    }

    fn explain(_err: &str) -> Option<String> {
        None
    }

    fn prompt_cache_gib() -> Option<f64> {
        None
    }

    fn rank_room(_local: u64) -> Option<Result<u64, String>> {
        None
    }
}

/// The pool now, read on the thread whose context is current; `problem` names a bad variable.
///
/// Upstream: `cuda_family_memory.zig:9  pub fn pool`.
///
/// # Errors
/// The context's attribute/memory read error.
pub fn pool<C: PoolContext, P: HostProbes>(
    ctx: &C,
    probes: &P,
    problem: &mut String,
) -> Result<Option<Pool>, tensorfold_cuda::Error> {
    pool_cached(ctx, probes, 0, problem)
}

/// The same pool, adding the checkpoint's cached bytes back to CUDA's free on unified Linux.
///
/// Upstream: `cuda_family_memory.zig:12  pub fn poolCached`.
///
/// # Errors
/// The context's attribute/memory read error.
pub fn pool_cached<C: PoolContext, P: HostProbes>(
    ctx: &C,
    probes: &P,
    cached: u64,
    problem: &mut String,
) -> Result<Option<Pool>, tensorfold_cuda::Error> {
    pool_for_cached(cfg!(target_os = "windows"), ctx, probes, cached, problem)
}

/// The served pool decision with only the OS and host probes supplied by a fixture.
///
/// Upstream: `cuda_family_memory.zig:25  pub fn poolFor`.
///
/// # Errors
/// The context's attribute/memory read error.
pub fn pool_for<C: PoolContext, P: HostProbes>(
    windows: bool,
    ctx: &C,
    probes: &P,
    problem: &mut String,
) -> Result<Option<Pool>, tensorfold_cuda::Error> {
    pool_for_cached(windows, ctx, probes, 0, problem)
}

/// Upstream: `cuda_family_memory.zig:28  pub fn poolForCached`.
///
/// # Errors
/// The context's attribute/memory read error.
pub fn pool_for_cached<C: PoolContext, P: HostProbes>(
    windows: bool,
    ctx: &C,
    probes: &P,
    cached: u64,
    problem: &mut String,
) -> Result<Option<Pool>, tensorfold_cuda::Error> {
    let unified = (ctx.attribute_integrated()?) != 0;
    let card = ctx.mem_info()?;
    let counts_text = probes.env("TENSORFOLD_UNIFIED_HOST_COUNTS");
    let wsl = match budget::wsl_pool(
        counts_text.as_deref(),
        probes.env("WSL_DISTRO_NAME").as_deref(),
    ) {
        Ok(v) => v,
        Err(_) => {
            *problem = tensorfold_core::environment_read::describe(
                "TENSORFOLD_UNIFIED_HOST_COUNTS",
                counts_text.as_deref().unwrap_or(""),
            );
            return Ok(None);
        }
    };
    let host_counts = budget::host_counts(unified, windows, wsl);
    let text = if host_counts {
        probes
            .proc_text("/proc/meminfo")
            .map(|b| String::from_utf8_lossy(&b).into_owned())
    } else {
        None
    };
    let zones = if host_counts {
        probes.proc_text("/proc/zoneinfo")
    } else {
        None
    };
    let measured = match budget::counts(
        host_counts,
        MemInfo {
            total: card.total as u64,
            available: card.free as u64,
        },
        text.as_deref(),
    ) {
        Ok(m) => m,
        Err(_) => {
            problem.push_str(
                "cannot read or parse /proc/meminfo's MemTotal and MemAvailable; refusing CUDA unified-memory admission",
            );
            return Ok(None);
        }
    };
    let available = budget::counting(measured, zones.as_deref());
    let free = budget::bound_free(
        host_counts,
        available.available,
        card.free as u64,
        cached,
    );
    let total = available.total;
    let reserve_text = probes.env("TENSORFOLD_MEMORY_RESERVE_GIB");
    let reserve = match budget::reserve_bytes(reserve_text.as_deref(), total, unified) {
        Ok(r) => r,
        Err(_) => {
            *problem = format!(
                "TENSORFOLD_MEMORY_RESERVE_GIB={}: a number of GiB from {} to the memory's size",
                reserve_text.unwrap_or_default(),
                budget::floor(unified).least
            );
            return Ok(None);
        }
    };
    let limit_text = probes.env("TENSORFOLD_CUDA_MEMORY_LIMIT_GB");
    let limit = match budget::limit_bytes(limit_text.as_deref()) {
        Ok(l) => l,
        Err(_) => {
            *problem = format!(
                "TENSORFOLD_CUDA_MEMORY_LIMIT_GB={}: a positive number of GiB whose byte count fits in a 64-bit size",
                limit_text.unwrap_or_default()
            );
            return Ok(None);
        }
    };
    Ok(Some(Pool {
        free,
        total,
        reserve,
        limit,
        unified,
        parked: free.saturating_sub(measured.available),
    }))
}

/// `F`'s weight bytes on this rank: tensors or files, a split's share, a tower beside; None if tensors are unreadable.
///
/// Upstream: `cuda_family_memory.zig:65  pub fn weights`.
///
/// # Errors
/// [`Error::WeightSizeOverflow`] when the sum overflows `u64`, or the family's placement error.
pub fn weights<F: FamilyMemory>(
    o: &Open<'_>,
    problem: &mut String,
) -> Result<Option<u64>, Error> {
    let counted: Option<u64> = match F::text_weight_bytes(o.dir) {
        Some(Ok(v)) => v,
        Some(Err(err)) => {
            *problem = format!("cannot read checkpoint tensor sizes ({err})");
            return Ok(None);
        }
        None => None,
    };
    let whole = if let Some(t) = counted {
        t
    } else if let Some(hook) = F::tensor_weight_bytes(o.dir, o.vision.is_some()) {
        match hook {
            Ok(v) => v,
            Err(err) => {
                *problem = format!("cannot read checkpoint tensor sizes ({err})");
                return Ok(None);
            }
        }
    } else {
        match budget::weight_bytes(o.dir) {
            Ok(v) => v,
            Err(err) => {
                *problem = format!(
                    "cannot estimate checkpoint weight files ({err}); refusing CUDA admission"
                );
                return Ok(None);
            }
        }
    };
    let text = if let Some(hook) = F::placement_weight_bytes(o.dir, o.tp, o.rank, o.drafts) {
        hook.map_err(Error::Other)?
    } else if let Some(hook) = F::weight_share(o.dir, whole, o.drafts, o.rank, o.tp) {
        match hook {
            Ok(v) => v,
            Err(err) => {
                *problem = F::explain(&err)
                    .unwrap_or_else(|| format!("cannot size this rank's weights ({err})"));
                return Ok(None);
            }
        }
    } else {
        whole
    };
    let adapter: u64 = match F::adapter_weight_bytes(o) {
        Some(Ok(v)) => v,
        Some(Err(err)) => {
            *problem = format!(
                "cannot size the loop adapter ({err}): give its .safetensors file with its .json beside it, and the base checkpoint's config.json"
            );
            return Ok(None);
        }
        None => 0,
    };
    let tower: u64 = if o.vision.is_some() {
        match F::vision_bytes(o.dir, o.rank, o.tp) {
            Some(Ok(v)) => v,
            Some(Err(err)) => {
                *problem = F::explain(&err)
                    .unwrap_or_else(|| format!("cannot size the vision tower ({err})"));
                return Ok(None);
            }
            None => 0,
        }
    } else {
        0
    };
    let with_adapter = text.checked_add(adapter).ok_or(Error::WeightSizeOverflow)?;
    with_adapter
        .checked_add(tower)
        .map(Some)
        .ok_or(Error::WeightSizeOverflow)
}

/// Logs, from 0.25 GiB, the free pages on the per-CPU lists that a pool's reading counted.
///
/// Upstream: `cuda_family_memory.zig:97  pub fn noteParked`.
pub fn note_parked(p: &Pool, what: &str) {
    if p.parked >= 1 << 28 {
        eprintln!(
            "{what} counts the {:.2} GiB free on the per-CPU page lists beyond their resting level (MemAvailable does not)",
            to_gib(p.parked)
        );
    }
}

/// The family's rank-agreed local room, else `local`.
///
/// Upstream: `cuda_family_memory.zig:102  pub fn room`.
///
/// # Errors
/// The family's rank refusal.
pub fn room<F: FamilyMemory>(local: u64) -> Result<u64, Error> {
    match F::rank_room(local) {
        Some(Ok(v)) => Ok(v),
        Some(Err(e)) => Err(Error::Other(e)),
        None => Ok(local),
    }
}

/// `o` with the family's own prompt-cache budget (`prompt_cache_gib`) when --prompt-cache-gib is not given.
///
/// Upstream: `cuda_family_memory.zig:108  pub fn familyOpen`.
#[must_use]
pub fn family_open_value<F: FamilyMemory>(o: &Open<'_>) -> Option<f64> {
    if o.prompt_cache_gib.is_some() {
        return o.prompt_cache_gib;
    }
    F::prompt_cache_gib()
}

/// The memory read as the server's `/v1/memory`.
///
/// Upstream: `cuda_family_memory.zig:116  pub fn read`.
pub fn read(reset_peak: bool) -> Option<tensorfold_engine::Memory> {
    let u = tensorfold_cuda::usage(reset_peak);
    Some(tensorfold_engine::Memory {
        active: u.device,
        cache: 0,
        peak: u.peak,
        pinned: u.host,
        limit: None,
    })
}

/// The loaded family's learn bytes (`loaded.learn_bytes`, else 0).
///
/// Upstream: `cuda_family_memory.zig:122  pub fn learnBytes`.
pub fn learn_bytes<L: LearnBytes>(loaded: &L) -> u64 {
    loaded.learn_bytes()
}

pub trait LearnBytes {
    fn learn_bytes(&self) -> u64 {
        0
    }
}

/// Upstream: `cuda_family_memory.zig:126  pub fn toGib`.
#[must_use]
pub fn to_gib(bytes: u64) -> f64 {
    bytes as f64 / (1u64 << 30) as f64
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    struct FakeContext {
        integrated: std::cell::Cell<i32>,
        card_free: Cell<usize>,
        missing: Cell<bool>,
    }

    impl FakeContext {
        fn new() -> FakeContext {
            FakeContext {
                integrated: Cell::new(1),
                card_free: Cell::new(40 << 30),
                missing: Cell::new(false),
            }
        }
    }

    impl PoolContext for FakeContext {
        fn attribute_integrated(&self) -> Result<i32, tensorfold_cuda::Error> {
            Ok(self.integrated.get())
        }

        fn mem_info(&self) -> Result<tensorfold_cuda::context::MemInfo, tensorfold_cuda::Error> {
            if self.missing.get() {
                return Err(tensorfold_cuda::Error::NotReady);
            }
            Ok(tensorfold_cuda::context::MemInfo {
                total: 64 << 30,
                free: self.card_free.get(),
            })
        }
    }

    #[derive(Default)]
    struct FakeProbes {
        text: Option<String>,
        zones: Option<String>,
        env: std::collections::HashMap<String, String>,
        probes: Cell<usize>,
        zone_probes: Cell<usize>,
    }

    impl HostProbes for FakeProbes {
        fn env(&self, name: &str) -> Option<String> {
            self.env.get(name).cloned()
        }

        fn proc_text(&self, path: &str) -> Option<Vec<u8>> {
            if path == "/proc/zoneinfo" {
                self.zone_probes.set(self.zone_probes.get() + 1);
                return self.zones.clone().map(String::into_bytes);
            }
            self.probes.set(self.probes.get() + 1);
            self.text.clone().map(String::into_bytes)
        }
    }

    struct Single;
    impl FamilyMemory for Single {}
    struct Pair;
    impl FamilyMemory for Pair {
        fn rank_room(local: u64) -> Option<Result<u64, String>> {
            Some(Ok(local.min(19)))
        }
    }

    /// Upstream: `cuda_family_memory.zig` "rank room is agreed before stream admission and preserves a single-rank family's pool".
    #[test]
    fn rank_room_is_agreed_before_stream_admission_and_preserves_a_single_rank_familys_pool() {
        assert_eq!(room::<Single>(30), Ok(30));
        assert_eq!(room::<Pair>(30), Ok(19));
        assert_eq!(room::<Pair>(7), Ok(7));
    }

    struct Plain;
    impl FamilyMemory for Plain {}
    struct Own;
    impl FamilyMemory for Own {
        fn prompt_cache_gib() -> Option<f64> {
            Some(1.0)
        }
    }

    /// Upstream: `cuda_family_memory.zig` "a family's own prompt-cache budget applies only where the operator set none".
    #[test]
    fn a_familys_own_prompt_cache_budget_applies_only_where_the_operator_set_none() {
        let unset = Open::new(std::path::Path::new("d"), "m");
        assert_eq!(family_open_value::<Plain>(&unset), None);
        assert_eq!(family_open_value::<Own>(&unset), Some(1.0));
        let mut off = Open::new(std::path::Path::new("d"), "m");
        off.prompt_cache_gib = Some(0.0);
        assert_eq!(family_open_value::<Own>(&off), Some(0.0));
    }

    struct Counted;
    impl FamilyMemory for Counted {
        fn tensor_weight_bytes(_: &std::path::Path, _: bool) -> Option<Result<u64, String>> {
            Some(Ok(1000))
        }
    }
    struct NoneAdapter;
    impl FamilyMemory for NoneAdapter {
        fn tensor_weight_bytes(_: &std::path::Path, _: bool) -> Option<Result<u64, String>> {
            Some(Ok(1000))
        }

        fn adapter_weight_bytes(o: &Open<'_>) -> Option<Result<u64, String>> {
            Some(Ok(if o.loop_adapter.is_some() { 500 } else { 0 }))
        }
    }
    struct BrokenAdapter;
    impl FamilyMemory for BrokenAdapter {
        fn tensor_weight_bytes(_: &std::path::Path, _: bool) -> Option<Result<u64, String>> {
            Some(Ok(1000))
        }

        fn adapter_weight_bytes(_: &Open<'_>) -> Option<Result<u64, String>> {
            Some(Err("FileNotFound".into()))
        }
    }
    struct Huge;
    impl FamilyMemory for Huge {
        fn tensor_weight_bytes(_: &std::path::Path, _: bool) -> Option<Result<u64, String>> {
            Some(Ok(u64::MAX - 499))
        }

        fn adapter_weight_bytes(_: &Open<'_>) -> Option<Result<u64, String>> {
            Some(Ok(500))
        }
    }
    struct Fits;
    impl FamilyMemory for Fits {
        fn tensor_weight_bytes(_: &std::path::Path, _: bool) -> Option<Result<u64, String>> {
            Some(Ok(u64::MAX - 499))
        }

        fn adapter_weight_bytes(_: &Open<'_>) -> Option<Result<u64, String>> {
            Some(Ok(499))
        }
    }

    /// Upstream: `cuda_family_memory.zig` "adapter bytes: a family with no hook, or a request with no adapter, keeps its weight bytes".
    #[test]
    fn adapter_bytes_a_family_with_no_hook_or_a_request_with_no_adapter_keeps_its_weight_bytes() {
        let mut problem = String::new();
        let open = Open::new(std::path::Path::new("d"), "test");
        assert_eq!(weights::<Counted>(&open, &mut problem), Ok(Some(1000)));
        assert_eq!(weights::<NoneAdapter>(&open, &mut problem), Ok(Some(1000)));
        let mut with = Open::new(std::path::Path::new("d"), "test");
        with.loop_adapter = Some("a.safetensors");
        assert_eq!(weights::<NoneAdapter>(&with, &mut problem), Ok(Some(1500)));
    }

    /// Upstream: `cuda_family_memory.zig` "adapter bytes: an adapter that cannot be sized refuses admission and names the problem".
    #[test]
    fn adapter_bytes_an_adapter_that_cannot_be_sized_refuses_admission_and_names_the_problem() {
        let mut problem = String::new();
        let open = Open::new(std::path::Path::new("d"), "test");
        assert_eq!(weights::<BrokenAdapter>(&open, &mut problem), Ok(None));
        assert!(problem.contains("cannot size the loop adapter (FileNotFound)"));
    }

    /// Upstream: `cuda_family_memory.zig` "adapter bytes: base and adapter bytes whose sum overflows 64 bits are refused, not trapped".
    #[test]
    fn adapter_bytes_base_and_adapter_bytes_whose_sum_overflows_64_bits_are_refused_not_trapped() {
        let mut problem = String::new();
        let open = Open::new(std::path::Path::new("d"), "test");
        assert_eq!(weights::<Huge>(&open, &mut problem), Err(Error::WeightSizeOverflow));
        assert_eq!(weights::<Fits>(&open, &mut problem), Ok(Some(u64::MAX)));
    }

    /// Upstream: `cuda_family_memory_test.zig` "Windows pool: real CUDA counts, OS selection, unified reserves and missing sources".
    #[test]
    fn windows_pool_real_cuda_counts_os_selection_unified_reserves_and_missing_sources() {
        let ctx = FakeContext::new();
        let mut probes = FakeProbes::default();
        let mut problem = String::new();
        let win = pool_for(true, &ctx, &probes, &mut problem).unwrap().unwrap();
        assert!(win.unified);
        assert_eq!(win.total, 64 << 30);
        assert_eq!(win.free, 40 << 30);
        assert_eq!(win.reserve, (64 << 30) / 10);
        assert_eq!(probes.probes.get(), 0);
        assert!(pool_for(false, &ctx, &probes, &mut problem).unwrap().is_none());
        probes.text = Some("MemTotal: broken\n".into());
        assert!(pool_for(false, &ctx, &probes, &mut problem).unwrap().is_none());
        probes.text = Some("MemTotal: 134217728 kB\nMemAvailable: 100663296 kB\n".into());
        ctx.card_free.set(128 << 30);
        let linux = pool_for(false, &ctx, &probes, &mut problem).unwrap().unwrap();
        ctx.card_free.set(40 << 30);
        assert!(linux.unified);
        assert_eq!(linux.total, 128 << 30);
        assert_eq!(linux.free, 96 << 30);
        assert_eq!(probes.probes.get(), 3);
        ctx.integrated.set(0);
        for windows in [false, true] {
            let discrete = pool_for(windows, &ctx, &probes, &mut problem).unwrap().unwrap();
            assert!(!discrete.unified);
            assert_eq!(discrete.total, 64 << 30);
            assert_eq!(discrete.reserve, 2 << 30);
        }
        assert_eq!(probes.probes.get(), 3);
        ctx.missing.set(true);
        ctx.integrated.set(1);
        assert!(matches!(pool_for(true, &ctx, &probes, &mut problem), Err(tensorfold_cuda::Error::NotReady)));
        assert!(matches!(pool_for(false, &ctx, &probes, &mut problem), Err(tensorfold_cuda::Error::NotReady)));
    }

    /// One zone whose CPU list holds `parked` bytes beyond its high_min, as kernel 6.7+ prints /proc/zoneinfo.
    fn zoneinfo(parked: u64) -> String {
        let hm = 2146u64;
        format!(
            "Node 0, zone   Normal\n  pages free     10\n  pagesets\n    cpu: 0\n              count:    {}\n              high:     5000\n              batch:    63\n              high_min: {hm}\n  vm stats threshold: 110\n  start_pfn:           4096\n",
            hm + parked / budget::PAGE_SIZE
        )
    }

    /// Upstream: `cuda_family_memory_test.zig` "a Linux unified pool counts the free pages parked on the per-CPU lists, at most MemTotal".
    #[test]
    fn a_linux_unified_pool_counts_the_free_pages_parked_on_the_per_cpu_lists_at_most_memtotal() {
        let ctx = FakeContext::new();
        let mut probes = FakeProbes::default();
        let mut problem = String::new();
        let g: u64 = 1 << 30;
        ctx.integrated.set(1);
        probes.text = Some("MemTotal: 134217728 kB\nMemAvailable: 100663296 kB\n".into());
        ctx.card_free.set(128 << 30);
        probes.zones = Some(zoneinfo(6 * g));
        assert_eq!(pool_for(false, &ctx, &probes, &mut problem).unwrap().unwrap().free, 102 * g);
        probes.zones = Some(zoneinfo(40 * g));
        assert_eq!(pool_for(false, &ctx, &probes, &mut problem).unwrap().unwrap().free, 128 * g);
        for zones in [None, Some(String::new()), Some("Node 0, zone Normal\n  pagesets\n    cpu: 0\n      count: x\n".into())] {
            probes.zones = zones;
            assert_eq!(pool_for(false, &ctx, &probes, &mut problem).unwrap().unwrap().free, 96 * g);
        }
        probes.zones = Some(zoneinfo(6 * g));
        probes.zone_probes.set(0);
        ctx.card_free.set(40 << 30);
        let windows = pool_for(true, &ctx, &probes, &mut problem).unwrap().unwrap();
        assert_eq!(windows.free, 40 << 30);
        ctx.integrated.set(0);
        let card = pool_for(false, &ctx, &probes, &mut problem).unwrap().unwrap();
        assert_eq!(card.free, 40 << 30);
        assert_eq!(probes.zone_probes.get(), 0);
    }

    /// Upstream: `cuda_family_memory_test.zig` "the pool names the parked share it counted, for the debug log line".
    #[test]
    fn the_pool_names_the_parked_share_it_counted_for_the_debug_log_line() {
        let ctx = FakeContext::new();
        let mut probes = FakeProbes::default();
        let mut problem = String::new();
        let g: u64 = 1 << 30;
        ctx.integrated.set(1);
        probes.text = Some("MemTotal: 134217728 kB\nMemAvailable: 130023424 kB\n".into());
        ctx.card_free.set(128 << 30);
        probes.zones = Some(zoneinfo(6 * g));
        assert_eq!(pool_for(false, &ctx, &probes, &mut problem).unwrap().unwrap().parked, 4 * g);
        probes.text = Some("MemTotal: 134217728 kB\nMemAvailable: 100663296 kB\n".into());
        assert_eq!(pool_for(false, &ctx, &probes, &mut problem).unwrap().unwrap().parked, 6 * g);
        ctx.card_free.set(100 << 30);
        assert_eq!(pool_for(false, &ctx, &probes, &mut problem).unwrap().unwrap().parked, 6 * g);
        ctx.card_free.set(90 << 30);
        assert_eq!(pool_for(false, &ctx, &probes, &mut problem).unwrap().unwrap().parked, 6 * g);
        ctx.card_free.set(128 << 30);
        probes.zones = None;
        assert_eq!(pool_for(false, &ctx, &probes, &mut problem).unwrap().unwrap().parked, 0);
    }

    /// Upstream: `cuda_family_memory_test.zig` "a GB10 after a 60 GB checkpoint read (6 Nov): clean checkpoint pages count as pool room".
    #[test]
    fn a_gb10_after_a_60_gb_checkpoint_read_clean_checkpoint_pages_count_as_pool_room() {
        let ctx = FakeContext::new();
        let mut probes = FakeProbes::default();
        let mut problem = String::new();
        let g: u64 = 1 << 30;
        probes.text = Some("MemTotal: 127535276 kB\nMemAvailable: 121477530 kB\n".into());
        ctx.card_free.set(6017 * g as usize / 100);
        probes.env.insert("TENSORFOLD_MEMORY_RESERVE_GIB".into(), "12.41".into());
        let p = pool_for(false, &ctx, &probes, &mut problem).unwrap().unwrap();
        let host: u64 = 121477530 * 1024;
        assert!(p.unified);
        assert_eq!(p.free, host);
        assert!((103.44 - to_gib(host - p.reserve)).abs() < 0.005);
        assert!((55.68 - to_gib(p.free - ctx.card_free.get() as u64)).abs() < 0.005);
        assert_eq!(p.free - p.reserve, p.room(0));
        assert!((103.44 - to_gib(p.room(0))).abs() < 0.005);
    }

    /// Upstream: `cuda_family_memory_test.zig` "a just-read 60 GB checkpoint keeps 1.3.2's budget without a pre-load page drop".
    #[test]
    fn a_just_read_60_gb_checkpoint_keeps_132s_budget_without_a_pre_load_page_drop() {
        let ctx = FakeContext::new();
        let mut probes = FakeProbes::default();
        let mut problem = String::new();
        let g: u64 = 1 << 30;
        probes.text = Some("MemTotal: 127535276 kB\nMemAvailable: 121477530 kB\n".into());
        ctx.card_free.set(6017 * g as usize / 100);
        probes.env.insert("TENSORFOLD_MEMORY_RESERVE_GIB".into(), "12.41".into());
        let weights = 60 * g;
        let p = pool_for_cached(false, &ctx, &probes, weights, &mut problem).unwrap().unwrap();
        let host: u64 = 121477530 * 1024;
        assert!(p.unified);
        assert_eq!(p.free, host);
        assert!((103.44 - to_gib(p.room(0))).abs() < 0.005);
        assert!(p.room(0) > weights);
        let streams = 8 * (2 * g);
        assert!((43.72 - to_gib(budget::cache_bytes(None, p.room(0), streams))).abs() < 0.01);
    }

    /// Upstream: `cuda_family_memory_test.zig` "a discrete card keeps its own counts: /proc is not read and its free is taken as reported".
    #[test]
    fn a_discrete_card_keeps_its_own_counts_proc_is_not_read_and_its_free_is_taken_as_reported() {
        let ctx = FakeContext::new();
        let mut probes = FakeProbes::default();
        let mut problem = String::new();
        ctx.integrated.set(0);
        probes.text = Some("MemTotal: 134217728 kB\nMemAvailable: 1048576 kB\n".into());
        ctx.card_free.set(30 << 30);
        for windows in [false, true] {
            let p = pool_for(windows, &ctx, &probes, &mut problem).unwrap().unwrap();
            assert!(!p.unified);
            assert_eq!(p.free, 30 << 30);
            assert_eq!(p.total, 64 << 30);
        }
        assert_eq!(probes.probes.get(), 0);
    }

    /// Upstream: `cuda_family_memory_test.zig` "Windows pool: WSL2 reads it too, TENSORFOLD_UNIFIED_HOST_COUNTS takes only 0 or 1, and refuses a typo by name".
    #[test]
    fn windows_pool_wsl2_reads_it_too_unified_host_counts_takes_only_0_or_1_and_refuses_a_typo_by_name() {
        let ctx = FakeContext::new();
        let mut probes = FakeProbes::default();
        let mut problem = String::new();
        ctx.integrated.set(1);
        probes.text = Some("MemTotal: 33554432 kB\nMemAvailable: 25165824 kB\n".into());
        probes.env.insert("WSL_DISTRO_NAME".into(), "Ubuntu".into());
        let wsl = pool_for(false, &ctx, &probes, &mut problem).unwrap().unwrap();
        assert_eq!(wsl.free, 40 << 30);
        assert_eq!(probes.probes.get(), 0);
        probes.env.insert("TENSORFOLD_UNIFIED_HOST_COUNTS".into(), "1".into());
        assert_eq!(pool_for(false, &ctx, &probes, &mut problem).unwrap().unwrap().free, 24 << 30);
        probes.env.remove("WSL_DISTRO_NAME");
        probes.env.insert("TENSORFOLD_UNIFIED_HOST_COUNTS".into(), "0".into());
        assert_eq!(pool_for(false, &ctx, &probes, &mut problem).unwrap().unwrap().free, 40 << 30);
        for typo in ["2", "01", "true", "yes"] {
            probes.env.insert("TENSORFOLD_UNIFIED_HOST_COUNTS".into(), typo.into());
            problem.clear();
            assert!(pool_for(false, &ctx, &probes, &mut problem).unwrap().is_none());
            assert!(problem.starts_with("TENSORFOLD_UNIFIED_HOST_COUNTS=\""));
        }
        probes.env.remove("TENSORFOLD_UNIFIED_HOST_COUNTS");
        assert_eq!(pool_for(false, &ctx, &probes, &mut problem).unwrap().unwrap().free, 24 << 30);
    }

    struct Tower;
    impl FamilyMemory for Tower {
        fn text_weight_bytes(_: &std::path::Path) -> Option<Result<Option<u64>, String>> {
            Some(Ok(Some(0)))
        }

        fn vision_bytes(_: &std::path::Path, _: u32, _: u32) -> Option<Result<u64, String>> {
            Some(Err("Hy4VisionRope2dPercent".into()))
        }

        fn explain(err: &str) -> Option<String> {
            if err == "Hy4VisionRope2dPercent" {
                Some("--vision: vision_config.rope_2d_percent must be 1.0".into())
            } else {
                None
            }
        }
    }
    struct PlainTower;
    impl FamilyMemory for PlainTower {
        fn text_weight_bytes(_: &std::path::Path) -> Option<Result<Option<u64>, String>> {
            Some(Ok(Some(0)))
        }

        fn vision_bytes(_: &std::path::Path, _: u32, _: u32) -> Option<Result<u64, String>> {
            Some(Err("Hy4VisionFullAttention".into()))
        }
    }

    /// Upstream: `cuda_family_memory_test.zig` "a vision tower's sizing refusal names the field, from the sizing path too".
    #[test]
    fn a_vision_towers_sizing_refusal_names_the_field_from_the_sizing_path_too() {
        let mut problem = String::new();
        let mut o = Open::new(std::path::Path::new("d"), "m");
        o.vision = Some(tensorfold_engine::VisionOpen::default());
        assert_eq!(weights::<Tower>(&o, &mut problem), Ok(None));
        assert_eq!(problem, "--vision: vision_config.rope_2d_percent must be 1.0");
        problem.clear();
        assert_eq!(weights::<PlainTower>(&o, &mut problem), Ok(None));
        assert_eq!(problem, "cannot size the vision tower (Hy4VisionFullAttention)");
    }

    /// Port-added: the weight-files admission path refuses a missing named shard before family loading.
    #[test]
    fn weight_files_admission_an_unreadable_named_shard_refuses_before_family_loading() {
        let dir = std::env::temp_dir().join(format!("tf-family-mem-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            dir.join("model.safetensors.index.json"),
            r#"{"weight_map":{"x":"missing.safetensors"}}"#,
        )
        .unwrap();
        struct PlainF;
        impl FamilyMemory for PlainF {}
        let o = Open::new(&dir, "test");
        let mut problem = String::new();
        assert_eq!(weights::<PlainF>(&o, &mut problem), Ok(None));
        assert!(problem.contains("refusing CUDA admission"));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
