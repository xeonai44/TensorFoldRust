//! CUDA memory admission arithmetic and host-pool validation, without a device.
//!
//! Port of `zig/src/native/cuda_memory.zig` (515 lines): the pool, counts,
//! reserve/limit, admission, cache budgets, host-memory probes and weight-file
//! sizing. Upstream's allocator/IO arguments become owned collections and
//! paths; the Linux/Windows OS probes are behind [`HostProbes`] so host-only
//! tests can supply fixtures.

use std::path::Path;

/// What /proc/meminfo says: MemTotal and MemAvailable in bytes (the page cache counts as available).
///
/// Upstream: `cuda_memory.zig:65  pub const MemInfo`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct MemInfo {
    pub total: u64,
    pub available: u64,
}

/// Why the admission refused.
#[derive(Debug, PartialEq)]
pub enum MemoryError {
    /// A variable's text is not a number in range.
    Invalid,
    /// Unified memory without a readable /proc/meminfo.
    HostMemoryUnavailable,
    /// No stream fits.
    NoStream,
    /// A fixed --parallel count the room cannot hold.
    TooMany,
}

impl std::fmt::Display for MemoryError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            MemoryError::Invalid => write!(f, "a memory variable is not a number in range"),
            MemoryError::HostMemoryUnavailable => write!(f, "the host memory cannot be read"),
            MemoryError::NoStream => write!(f, "no stream fits"),
            MemoryError::TooMany => write!(f, "the fixed stream count exceeds the room"),
        }
    }
}

impl std::error::Error for MemoryError {}

/// A malformed environment override (upstream `error.InvalidEnvironment`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InvalidEnvironment;

impl std::fmt::Display for InvalidEnvironment {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("InvalidEnvironment")
    }
}
impl std::error::Error for InvalidEnvironment {}

/// Why weight-file sizing refused.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WeightError {
    NoIndex,
    NoWeightMap,
    InvalidWeightMap,
    InvalidWeightFile,
    WeightSizeOverflow,
    FileNotFound(String),
    Json(String),
    Io(String),
}

impl std::fmt::Display for WeightError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            WeightError::NoIndex => f.write_str("NoIndex"),
            WeightError::NoWeightMap => f.write_str("NoWeightMap"),
            WeightError::InvalidWeightMap => f.write_str("InvalidWeightMap"),
            WeightError::InvalidWeightFile => f.write_str("InvalidWeightFile"),
            WeightError::WeightSizeOverflow => f.write_str("WeightSizeOverflow"),
            WeightError::FileNotFound(p) => write!(f, "FileNotFound: {p}"),
            WeightError::Json(e) => write!(f, "Json: {e}"),
            WeightError::Io(e) => write!(f, "Io: {e}"),
        }
    }
}
impl std::error::Error for WeightError {}

/// The page size `std.heap.pageSize` reports on the platforms upstream runs on.
pub const PAGE_SIZE: u64 = if cfg!(target_os = "macos") { 16384 } else { 4096 };

/// Upstream: `meminfo` (cuda_memory.zig:90).
pub fn meminfo(text: &str) -> Option<MemInfo> {
    let mut total: Option<u64> = None;
    let mut available: Option<u64> = None;
    for row in text.split('\n') {
        // the tokenizer skips blank rows (a trailing newline is not one)
        let mut words = row.split([':', ' ', '\t']).filter(|w| !w.is_empty());
        let key = match words.next() {
            Some(k) => k,
            None => continue,
        };
        let is_total = key == "MemTotal";
        if !is_total && key != "MemAvailable" {
            continue;
        }
        let kib: u64 = words.next()?.parse().ok()?;
        if words.next()? != "kB" || words.next().is_some() {
            return None;
        }
        let bytes = kib.checked_mul(1024)?;
        if is_total {
            if total.is_some() {
                return None;
            }
            total = Some(bytes);
        } else {
            if available.is_some() {
                return None;
            }
            available = Some(bytes);
        }
    }
    let t = total?;
    let a = available?;
    if t > 0 && a <= t {
        Some(MemInfo { total: t, available: a })
    } else {
        None
    }
}

/// MemAvailable plus the free pages parked on the per-CPU lists (`zones`, read after it), at most MemTotal.
///
/// Upstream: `cuda_memory.zig:111  pub fn counting`.
pub fn counting(m: MemInfo, zones: Option<&[u8]>) -> MemInfo {
    let Some(zones) = zones else {
        return m;
    };
    let parked = tensorfold_core::parked_pages::bytes(zones, PAGE_SIZE);
    MemInfo {
        total: m.total,
        available: m.total.min(m.available.saturating_add(parked)),
    }
}

/// Half the remaining room, with the old default as a floor, never beyond the room.
///
/// Upstream: `cuda_memory.zig:129  pub fn automaticCache`.
pub fn automatic_cache(room: u64, minimum: u64) -> u64 {
    room.min(minimum.max(room / 2))
}

/// Unified caches scale after streams; discrete cards retain the 8 GiB host default unless explicitly sized.
///
/// Upstream: `cuda_memory.zig:135  pub fn hostCacheBudget`.
pub fn host_cache_budget(
    asked: Option<f64>,
    available: u64,
    room: u64,
    streams: u64,
    unified: bool,
) -> u64 {
    let left = if unified {
        available.saturating_sub(streams).min(room.saturating_sub(streams))
    } else {
        available
    };
    if let Some(g) = asked {
        let want = if g > 0.0 { (g * (1u64 << 30) as f64) as u64 } else { 0 };
        return want.min(available / 2);
    }
    if unified {
        automatic_cache(left, 8 << 30)
    } else {
        (8u64 << 30).min(available / 2)
    }
}

/// A host's own memory and env probes (`cuda_memory.zig`'s `procText`, `getenv`, `windowsMem`).
pub trait HostProbes {
    fn env(&self, name: &str) -> Option<String>;
    fn proc_text(&self, path: &str) -> Option<Vec<u8>>;
    /// Windows' physical memory when the host is Windows; None elsewhere.
    fn windows_mem(&self) -> Option<MemInfo> {
        None
    }
}

/// The process environment and the host's `/proc` files.
pub struct ProcessProbes;

impl HostProbes for ProcessProbes {
    fn env(&self, name: &str) -> Option<String> {
        std::env::var(name).ok()
    }

    fn proc_text(&self, path: &str) -> Option<Vec<u8>> {
        std::fs::read(path).ok()
    }

    #[cfg(target_os = "windows")]
    fn windows_mem(&self) -> Option<MemInfo> {
        windows_mem()
    }
}

/// Pinned host-cache room, after the CUDA streams when memory is unified.
///
/// Upstream: `cuda_memory.zig:123  pub fn hostCacheBytes`.
pub fn host_cache_bytes<P: HostProbes>(
    probes: &P,
    asked: Option<f64>,
    room: u64,
    streams: u64,
    unified: bool,
) -> u64 {
    let m = if cfg!(target_os = "windows") {
        match probes.windows_mem() {
            Some(m) => m,
            None => return 0,
        }
    } else {
        let Some(text) = probes.proc_text("/proc/meminfo") else {
            return 0;
        };
        let text = String::from_utf8_lossy(&text);
        let Some(m) = meminfo(&text) else {
            return 0;
        };
        let zones = probes.proc_text("/proc/zoneinfo");
        counting(m, zones.as_deref())
    };
    host_cache_budget(asked, m.available, room, streams, unified)
}

/// CUDA allocation room after the reserve and optional process-memory cap.
///
/// Upstream: `cuda_memory.zig:174  pub const Pool`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Pool {
    pub free: u64,
    pub total: u64,
    pub reserve: u64,
    pub limit: Option<u64>,
    pub unified: bool,
    /// the part of `free` parked on the per-CPU page lists
    pub parked: u64,
}

impl Pool {
    /// Bytes the engine may still allocate on top of `held`. Upstream:
    /// `room` (cuda_memory.zig:184).
    pub fn room(&self, held: u64) -> u64 {
        let left = self.free.saturating_sub(self.reserve);
        match self.limit {
            Some(cap) => left.min(cap.saturating_sub(held)),
            None => left,
        }
    }
}

/// The reserve's default share and floor, and the least GiB a variable may set: unified memory is the OS's too.
///
/// Upstream: `cuda_memory.zig:190  pub const Floor`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Floor {
    pub least: f64,
    pub at_least: u64,
    pub share: u64,
}

const GIB: f64 = (1u64 << 30) as f64;

/// Upstream: `floor` (cuda_memory.zig:192).
pub fn floor(unified: bool) -> Floor {
    if unified {
        Floor { least: 2.0, at_least: 4 << 30, share: 10 }
    } else {
        Floor { least: 0.5, at_least: 1 << 30, share: 32 }
    }
}

/// TENSORFOLD_MEMORY_RESERVE_GIB (from the floor's least up to the pool's size), else the floor's share of the pool.
///
/// Upstream: `reserveBytes` (cuda_memory.zig:198).
pub fn reserve_bytes(text: Option<&str>, total: u64, unified: bool) -> Result<u64, MemoryError> {
    let f = floor(unified);
    let t = text.unwrap_or("").trim();
    if t.is_empty() {
        return Ok(f.at_least.max(total / f.share));
    }
    let g: f64 = t.parse().map_err(|_| MemoryError::Invalid)?;
    if g < f.least {
        return Err(MemoryError::Invalid);
    }
    let bytes = scaled_bytes(g)?;
    if bytes <= total { Ok(bytes) } else { Err(MemoryError::Invalid) }
}

/// TENSORFOLD_CUDA_MEMORY_LIMIT_GB in bytes; None when unset. Upstream: `limitBytes` (cuda_memory.zig:209).
pub fn limit_bytes(text: Option<&str>) -> Result<Option<u64>, MemoryError> {
    let t = match text {
        None => return Ok(None),
        Some(t) => t.trim(),
    };
    if t.is_empty() {
        return Ok(None);
    }
    let g: f64 = t.parse().map_err(|_| MemoryError::Invalid)?;
    Ok(Some(scaled_bytes(g)?))
}

fn scaled_bytes(g: f64) -> Result<u64, MemoryError> {
    let bytes = g * GIB;
    let upper: f64 = 18446744073709551616.0; // 2^64
    if !(bytes.is_finite() && bytes >= 1.0 && bytes < upper) {
        return Err(MemoryError::Invalid);
    }
    Ok(bytes as u64)
}

/// Free streams use no room; admit all asked when they fit, refusing zero or an oversized fixed count.
///
/// Upstream: `admit` (cuda_memory.zig:224).
pub fn admit(room: u64, stream: u64, free: u32, asked: u32, fixed: bool) -> Result<u32, MemoryError> {
    let more: u32 = if stream == 0 {
        asked
    } else {
        match room.checked_div(stream) {
            Some(q) => u32::try_from(q).unwrap_or(u32::MAX),
            None => u32::MAX,
        }
    };
    let fits = free.saturating_add(more);
    if fits == 0 {
        return Err(MemoryError::NoStream);
    }
    if fits >= asked {
        return Ok(asked);
    }
    if fixed { Err(MemoryError::TooMany) } else { Ok(fits) }
}

/// The room admission adds streams in: none for a family that allocated at open every stream it can serve.
///
/// Upstream: `growRoom` (cuda_memory.zig:233).
pub fn grow_room(room: u64, grows: bool) -> u64 {
    if grows { room } else { 0 }
}

/// Device cache after the streams: an explicit budget, else half the room with the old 16 GiB floor.
///
/// Upstream: `cacheBytes` (cuda_memory.zig:239).
pub fn cache_bytes(asked: Option<f64>, room: u64, streams: u64) -> u64 {
    let left = room.saturating_sub(streams);
    if let Some(g) = asked {
        return left.min(if g > 0.0 { (g * GIB) as u64 } else { 0 });
    }
    // A sentinel asks for the historical floor while placement has not counted streams yet.
    if room == u64::MAX {
        left.min(16 << 30)
    } else {
        automatic_cache(left, 16 << 30)
    }
}

/// Integrated devices count procfs on Linux; Windows and WSL2 (`wslPool`: procfs is WSL's RAM) read CUDA's pool.
///
/// Upstream: `hostCounts` (cuda_memory.zig:276).
pub fn host_counts(unified: bool, windows: bool, wsl_pool: bool) -> bool {
    unified && !windows && !wsl_pool
}

/// TENSORFOLD_UNIFIED_HOST_COUNTS (its registry row takes only 0 or 1): 0 reads the pool; unset, WSL2 reads it.
///
/// Upstream: `wslPool` (cuda_memory.zig:279).
pub fn wsl_pool(override_text: Option<&str>, wsl_distro: Option<&str>) -> Result<bool, InvalidEnvironment> {
    let procfs = tensorfold_core::environment_read::parse("TENSORFOLD_UNIFIED_HOST_COUNTS", override_text)
        .map_err(|_| InvalidEnvironment)?;
    Ok(match procfs {
        None => wsl_distro.is_some(),
        Some(n) => n == 0,
    })
}

/// `wslPool` for the process environment; a malformed override is refused by name in `problem`.
pub fn process_wsl_pool<P: HostProbes>(probes: &P, problem: &mut String) -> Option<bool> {
    let raw = probes.env("TENSORFOLD_UNIFIED_HOST_COUNTS");
    match wsl_pool(raw.as_deref(), probes.env("WSL_DISTRO_NAME").as_deref()) {
        Ok(v) => Some(v),
        Err(_) => {
            *problem = tensorfold_core::environment_read::describe(
                "TENSORFOLD_UNIFIED_HOST_COUNTS",
                raw.as_deref().unwrap_or(""),
            );
            None
        }
    }
}

/// Integrated GPUs on Linux require validated /proc/meminfo counts; Windows and discrete devices use CUDA's counts.
///
/// Upstream: `counts` (cuda_memory.zig:303).
pub fn counts(unified: bool, card: MemInfo, text: Option<&str>) -> Result<MemInfo, MemoryError> {
    if unified {
        return meminfo(text.ok_or(MemoryError::HostMemoryUnavailable)?)
            .ok_or(MemoryError::HostMemoryUnavailable);
    }
    Ok(card)
}

/// Unified free: MemAvailable when CUDA fits the checkpoint's bytes, else those bytes added back (#1857).
///
/// Upstream: `boundFree` (cuda_memory.zig:310).
pub fn bound_free(host_counts: bool, counted: u64, card_free: u64, cached: u64) -> u64 {
    if !host_counts {
        return counted;
    }
    if card_free < cached {
        counted.min(card_free.saturating_add(cached))
    } else {
        counted
    }
}

/// A CUDA context's two pool readings, unsafe-free for fixtures.
pub trait PoolContext {
    fn attribute_integrated(&self) -> Result<i32, tensorfold_cuda::Error>;
    fn mem_info(&self) -> Result<tensorfold_cuda::context::MemInfo, tensorfold_cuda::Error>;
}

impl PoolContext for tensorfold_cuda::Context<'_> {
    fn attribute_integrated(&self) -> Result<i32, tensorfold_cuda::Error> {
        self.attribute(tensorfold_cuda::abi::DEVICE_ATTRIBUTE_INTEGRATED)
    }

    fn mem_info(&self) -> Result<tensorfold_cuda::context::MemInfo, tensorfold_cuda::Error> {
        tensorfold_cuda::Context::mem_info(self)
    }
}

/// The pool now (upstream `readPool`): card counts, host counts, reserve and limit.
///
/// # Errors
/// The context's attribute/memory read error.
pub fn read_pool<C: PoolContext, P: HostProbes>(
    ctx: &C,
    probes: &P,
    problem: &mut String,
) -> Result<Option<Pool>, tensorfold_cuda::Error> {
    let unified = (ctx.attribute_integrated()?) != 0;
    let card = ctx.mem_info()?;
    let wsl_pool = match process_wsl_pool(probes, problem) {
        Some(v) => v,
        None => return Ok(None),
    };
    let host_counts = host_counts(unified, cfg!(target_os = "windows"), wsl_pool);
    let text = if host_counts {
        probes.proc_text("/proc/meminfo").map(|b| String::from_utf8_lossy(&b).into_owned())
    } else {
        None
    };
    let zones = if host_counts { probes.proc_text("/proc/zoneinfo") } else { None };
    let measured = match counts(
        host_counts,
        MemInfo { total: card.total as u64, available: card.free as u64 },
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
    let available = counting(measured, zones.as_deref());
    let free = bound_free(host_counts, available.available, card.free as u64, 0);
    let reserve_text = probes.env("TENSORFOLD_MEMORY_RESERVE_GIB");
    let limit_text = probes.env("TENSORFOLD_CUDA_MEMORY_LIMIT_GB");
    let reserve = match reserve_bytes(reserve_text.as_deref(), available.total, unified) {
        Ok(r) => r,
        Err(_) => {
            *problem = format!(
                "TENSORFOLD_MEMORY_RESERVE_GIB={}: a number of GiB from {} to the memory's size",
                reserve_text.unwrap_or_default(),
                floor(unified).least
            );
            return Ok(None);
        }
    };
    let limit = match limit_bytes(limit_text.as_deref()) {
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
        total: available.total,
        reserve,
        limit,
        unified,
        parked: free.saturating_sub(measured.available),
    }))
}

/// Bytes of the checkpoint's safetensors (the weight map's files, else the folder's own), near enough to refuse early.
///
/// Upstream: `weightBytes` (cuda_memory.zig:6).
///
/// # Errors
/// Missing/malformed named shards, malformed indexes, unreadable files or overflow.
pub fn weight_bytes(dir: &Path) -> Result<u64, WeightError> {
    mapped(dir).or_else(|err| match err {
        WeightError::NoIndex | WeightError::NoWeightMap => listed(dir),
        other => Err(other),
    })
}

fn mapped(dir: &Path) -> Result<u64, WeightError> {
    let path = dir.join("model.safetensors.index.json");
    let text = match std::fs::read_to_string(&path) {
        Ok(t) => t,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Err(WeightError::NoIndex),
        Err(e) => return Err(WeightError::Io(e.to_string())),
    };
    let parsed: serde_json::Value =
        serde_json::from_str(&text).map_err(|e| WeightError::Json(e.to_string()))?;
    let map = match parsed.as_object().and_then(|o| o.get("weight_map")) {
        Some(m) => m,
        None => return Err(WeightError::NoWeightMap),
    };
    let map = map.as_object().ok_or(WeightError::InvalidWeightMap)?;
    let mut seen = std::collections::HashSet::new();
    let mut total: u64 = 0;
    for value in map.values() {
        let name = value.as_str().ok_or(WeightError::InvalidWeightMap)?;
        if !seen.insert(name.to_string()) {
            continue;
        }
        let meta = match std::fs::metadata(dir.join(name)) {
            Ok(m) => m,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                return Err(WeightError::FileNotFound(name.to_string()));
            }
            Err(e) => return Err(WeightError::Io(e.to_string())),
        };
        if !meta.is_file() {
            return Err(WeightError::InvalidWeightFile);
        }
        total = total.checked_add(meta.len()).ok_or(WeightError::WeightSizeOverflow)?;
    }
    Ok(total)
}

fn listed(dir: &Path) -> Result<u64, WeightError> {
    let entries = std::fs::read_dir(dir).map_err(|e| WeightError::Io(e.to_string()))?;
    let mut total: u64 = 0;
    for entry in entries {
        let entry = entry.map_err(|e| WeightError::Io(e.to_string()))?;
        let name = entry.file_name();
        let name = name.to_string_lossy();
        if !name.ends_with(".safetensors") {
            continue;
        }
        let meta = entry.metadata().map_err(|e| WeightError::Io(e.to_string()))?;
        if !meta.is_file() {
            return Err(WeightError::InvalidWeightFile);
        }
        total = total.checked_add(meta.len()).ok_or(WeightError::WeightSizeOverflow)?;
    }
    Ok(total)
}

#[cfg(target_os = "windows")]
fn windows_mem() -> Option<MemInfo> {
    #[repr(C)]
    struct MemoryStatusEx {
        dw_length: u32,
        dw_memory_load: u32,
        ull_total_phys: u64,
        ull_avail_phys: u64,
        ull_total_page_file: u64,
        ull_avail_page_file: u64,
        ull_total_virtual: u64,
        ull_avail_virtual: u64,
        ull_avail_extended_virtual: u64,
    }
    unsafe extern "system" {
        fn GlobalMemoryStatusEx(buffer: *mut MemoryStatusEx) -> i32;
    }
    let mut s = MemoryStatusEx {
        dw_length: std::mem::size_of::<MemoryStatusEx>() as u32,
        dw_memory_load: 0,
        ull_total_phys: 0,
        ull_avail_phys: 0,
        ull_total_page_file: 0,
        ull_avail_page_file: 0,
        ull_total_virtual: 0,
        ull_avail_virtual: 0,
        ull_avail_extended_virtual: 0,
    };
    // SAFETY: `s` is a valid zero-initialised buffer of the documented size.
    if unsafe { GlobalMemoryStatusEx(&mut s) } == 0 {
        return None;
    }
    Some(MemInfo { total: s.ull_total_phys, available: s.ull_avail_phys })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `cuda_memory.zig` "the memory plan: reserve, cap, and admission that fails closed".
    #[test]
    fn the_memory_plan_reserve_cap_and_admission_that_fails_closed() {
        let g: u64 = 1 << 30;
        assert_eq!(Ok(4 * g), reserve_bytes(None, 24 * g, true));
        assert_eq!(Ok(12 * g), reserve_bytes(Some(""), 120 * g, true));
        assert_eq!(Ok(3 * g), reserve_bytes(Some("3"), 120 * g, true));
        assert_eq!(Err(MemoryError::Invalid), reserve_bytes(Some("1"), 120 * g, true));
        assert_eq!(Err(MemoryError::Invalid), reserve_bytes(Some("200"), 120 * g, true));
        assert_eq!(Ok(g), reserve_bytes(None, 24 * g, false));
        assert_eq!(Ok(3 * g), reserve_bytes(None, 96 * g, false));
        assert_eq!(Ok(g / 2), reserve_bytes(Some("0.5"), 24 * g, false));
        assert_eq!(Err(MemoryError::Invalid), reserve_bytes(Some("0.25"), 24 * g, false));
        assert_eq!(Ok(None), limit_bytes(None));
        assert_eq!(Ok(Some(40 * g)), limit_bytes(Some("40")));
        assert_eq!(Err(MemoryError::Invalid), limit_bytes(Some("0")));
        let p = Pool { free: 70 * g, total: 96 * g, reserve: 10 * g, limit: None, unified: false, parked: 0 };
        assert_eq!(60 * g, p.room(20 * g));
        let capped = Pool { free: 70 * g, total: 96 * g, reserve: 10 * g, limit: Some(30 * g), unified: false, parked: 0 };
        assert_eq!(10 * g, capped.room(20 * g));
        assert_eq!(Ok(8), admit(60 * g, g, 0, 8, false));
        assert_eq!(Ok(5), admit(5 * g + 1, g, 0, 8, false));
        assert_eq!(Err(MemoryError::TooMany), admit(5 * g, g, 0, 8, true));
        assert_eq!(Err(MemoryError::NoStream), admit(g - 1, g, 0, 8, false));
        assert_eq!(Ok(2), admit(2 * g, g + g / 2, 1, 4, false));
        assert_eq!(Ok(1), admit(g - 1, g, 1, 8, false));
        assert_eq!(Err(MemoryError::TooMany), admit(2 * g, g, 1, 4, true));
    }

    /// Upstream: `cuda_memory.zig` "a family that allocates every stream at open is admitted only the streams it holds".
    #[test]
    fn a_family_that_allocates_every_stream_at_open_is_admitted_only_the_streams_it_holds() {
        let g: u64 = 1 << 30;
        assert_eq!(Err(MemoryError::TooMany), admit(grow_room(g, false), g, 64, 65, true));
        assert_eq!(Ok(3), admit(grow_room(g, false), g, 3, 8, false));
        assert_eq!(Ok(8), admit(grow_room(0, false), g, 8, 8, true));
        assert_eq!(Ok(65), admit(grow_room(g, true), g, 64, 65, true));
    }

    /// Upstream: `cuda_memory.zig` "the prompt cache: half the streams' room with a floor unless the flag sizes it".
    #[test]
    fn the_prompt_cache_half_the_streams_room_with_a_floor_unless_the_flag_sizes_it() {
        let g: u64 = 1 << 30;
        assert_eq!(26 * g, cache_bytes(None, 60 * g, 8 * g));
        assert_eq!(10 * g, cache_bytes(None, 18 * g, 8 * g));
        assert_eq!(4 * g, cache_bytes(Some(4.0), 60 * g, 8 * g));
        assert_eq!(52 * g, cache_bytes(Some(64.0), 60 * g, 8 * g));
        assert_eq!(0, cache_bytes(Some(0.0), 60 * g, 8 * g));
        assert_eq!(0, cache_bytes(None, 6 * g, 8 * g));
    }

    /// Upstream: `cuda_memory.zig` "integrated counts: procfs on Linux, the CUDA pool under WSL2 or when asked".
    #[test]
    fn integrated_counts_procfs_on_linux_the_cuda_pool_under_wsl2_or_when_asked() {
        assert_eq!(Ok(false), wsl_pool(None, None));
        assert_eq!(Ok(true), wsl_pool(None, Some("Ubuntu")));
        assert_eq!(Ok(true), wsl_pool(Some(" "), Some("Ubuntu")));
        assert_eq!(Ok(false), wsl_pool(Some("1"), Some("Ubuntu")));
        assert_eq!(Ok(true), wsl_pool(Some("0"), None));
        for typo in ["2", "01", "true", "yes", " 1"] {
            assert_eq!(Err(InvalidEnvironment), wsl_pool(Some(typo), Some("Ubuntu")));
        }
        assert!(host_counts(true, false, false));
        assert!(!host_counts(true, false, true));
        assert!(!host_counts(true, true, false));
        assert!(!host_counts(false, false, false));
    }

    /// Upstream: `cuda_memory.zig` "counting: the per-CPU lists' parked pages raise MemAvailable, at most MemTotal; nothing without them".
    #[test]
    fn counting_the_per_cpu_lists_parked_pages_raise_memavailable_at_most_memtotal_nothing_without_them() {
        let m = MemInfo { total: 128 << 30, available: 96 << 30 };
        let zones = format!(
            "  pagesets\n    cpu: 0\n      count: {}\n      high_min: 10\n",
            10 + (6u64 << 30) / PAGE_SIZE
        );
        assert_eq!(
            counting(m, Some(zones.as_bytes())),
            MemInfo { total: 128 << 30, available: 102 << 30 }
        );
        assert_eq!(
            counting(MemInfo { total: 128 << 30, available: 125 << 30 }, Some(zones.as_bytes())),
            MemInfo { total: 128 << 30, available: 128 << 30 }
        );
        assert_eq!(counting(m, None), m);
        assert_eq!(counting(m, Some(b"  pagesets\n    cpu: 0\n      count: x\n")), m);
    }

    /// Upstream: `cuda_memory.zig` "meminfo: total and available in bytes".
    #[test]
    fn meminfo_total_and_available_in_bytes() {
        let m = meminfo("MemTotal:       131072 kB\nMemFree:          1024 kB\nMemAvailable:    65536 kB\n").unwrap();
        assert_eq!(131072 * 1024, m.total);
        assert_eq!(65536 * 1024, m.available);
        assert!(meminfo("MemTotal: 5 kB\n").is_none());
    }

    /// Upstream: `cuda_memory.zig` "unified admission refuses missing or malformed host memory".
    #[test]
    fn unified_admission_refuses_missing_or_malformed_host_memory() {
        let card = MemInfo { total: 128 << 30, available: 100 << 30 };
        for text in [
            None,
            Some(""),
            Some("MemTotal: 131072 kB\n"),
            Some("MemTotal: bad kB\nMemAvailable: 1024 kB\n"),
            Some("MemTotal: 131072 MB\nMemAvailable: 1024 MB\n"),
            Some("MemTotal: 0 kB\nMemAvailable: 0 kB\n"),
            Some("MemTotal: 1024 kB\nMemAvailable: 2048 kB\n"),
            Some("MemTotal: 18014398509481984 kB\nMemAvailable: 1024 kB\n"),
            Some("MemTotal: 131072 kB\nMemTotal: 131072 kB\nMemAvailable: 1024 kB\n"),
        ] {
            assert_eq!(Err(MemoryError::HostMemoryUnavailable), counts(true, card, text));
        }
        assert_eq!(Ok(card), counts(false, card, None));
        assert_eq!(
            Ok(MemInfo { total: 131072 * 1024, available: 65536 * 1024 }),
            counts(true, card, Some("MemTotal: 131072 kB\nMemAvailable: 65536 kB\n"))
        );
    }

    /// Upstream: `cuda_memory.zig` "memory limit refuses an oversized finite value and the rounded u64 boundary".
    #[test]
    fn memory_limit_refuses_an_oversized_finite_value_and_the_rounded_u64_boundary() {
        assert_eq!(Err(MemoryError::Invalid), limit_bytes(Some("1e300")));
        assert_eq!(Err(MemoryError::Invalid), limit_bytes(Some("17179869184")));
        assert_eq!(Err(MemoryError::Invalid), limit_bytes(Some("17179869183.9999995")));
        assert_eq!(
            Ok(Some(u64::MAX - 2047)),
            limit_bytes(Some("17179869183.9999980926513671875"))
        );
    }

    /// Upstream: `cuda_memory.zig` "a just-read checkpoint keeps 1.3.2's budget when CUDA can fit its bytes".
    #[test]
    fn a_just_read_checkpoint_keeps_132s_budget_when_cuda_can_fit_its_bytes() {
        let g: u64 = 1 << 30;
        let host: u64 = 121477530 * 1024;
        let card: u64 = 6017 * g / 100;
        assert_eq!(host, bound_free(true, host, card, 60 * g));
        assert_eq!(60 * g + 10 * g, bound_free(true, host, 10 * g, 60 * g));
        assert_eq!(40 * g, bound_free(false, 40 * g, 30 * g, 99 * g));
    }

    /// Upstream: `cuda_memory.zig` "CUDA cache default counts streams before taking half the unified room".
    #[test]
    fn cuda_cache_default_counts_streams_before_taking_half_the_unified_room() {
        const GIB: u64 = 1 << 30;
        let room = 88 * GIB;
        let stream_bytes = 6 * GIB;
        let n = admit(room, stream_bytes, 0, 8, false).unwrap();
        assert_eq!(8, n);
        assert_eq!(20 * GIB, host_cache_budget(None, 96 * GIB, room, n as u64 * stream_bytes, true));
        assert_eq!(20 * GIB, cache_bytes(None, room, n as u64 * stream_bytes));
        assert_eq!(8 * GIB, host_cache_budget(None, 16 * GIB, 16 * GIB, 6 * GIB, true));
        assert_eq!(4 * GIB, host_cache_budget(None, 16 * GIB, 8 * GIB, 4 * GIB, true));
        assert_eq!(0, host_cache_budget(Some(0.0), 96 * GIB, room, n as u64 * stream_bytes, true));
        assert_eq!(12 * GIB, host_cache_budget(Some(12.0), 96 * GIB, room, n as u64 * stream_bytes, true));
        assert_eq!(12 * GIB, host_cache_budget(Some(12.0), 96 * GIB, 8 * GIB, 16 * GIB, true));
        assert_eq!(8 * GIB, host_cache_budget(None, 96 * GIB, 2 * GIB, 48 * GIB, false));
        assert_eq!(0, cache_bytes(Some(0.0), room, n as u64 * stream_bytes));
        assert_eq!(12 * GIB, cache_bytes(Some(12.0), room, n as u64 * stream_bytes));
    }

    /// Upstream: `cuda_memory.zig` "CUDA cache default on discrete CUDA keeps eight GiB of host snapshots on a large host unless asked".
    #[test]
    fn cuda_cache_default_on_discrete_cuda_keeps_eight_gib_of_host_snapshots_on_a_large_host_unless_asked() {
        const GIB: u64 = 1 << 30;
        assert_eq!(8 * GIB, host_cache_budget(None, 700 * GIB, 88 * GIB, 56 * GIB, false));
        assert_eq!(4 * GIB, host_cache_budget(None, 8 * GIB, 88 * GIB, 56 * GIB, false));
        assert_eq!(32 * GIB, host_cache_budget(Some(32.0), 700 * GIB, 88 * GIB, 56 * GIB, false));
        assert_eq!(0, host_cache_budget(Some(0.0), 700 * GIB, 88 * GIB, 56 * GIB, false));
    }

    /// Port-added: the weight map counts each named file once, missing/malformed indexes refuse.
    #[test]
    fn weight_bytes_counts_mapped_files_once_and_falls_back_without_a_map() {
        let dir = std::env::temp_dir().join(format!("tf-cuda-memory-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("tensors")).unwrap();
        std::fs::write(dir.join("model-00001-of-00001.safetensors"), [b'w'; 10]).unwrap();
        std::fs::write(dir.join("tensors/native-QB.safetensors"), [b'q'; 7]).unwrap();
        std::fs::write(dir.join("stray.safetensors"), [b's'; 100]).unwrap();
        assert_eq!(weight_bytes(&dir), Ok(110));
        std::fs::write(
            dir.join("model.safetensors.index.json"),
            r#"{"weight_map":{"a":"model-00001-of-00001.safetensors","b":"tensors/native-QB.safetensors","c":"model-00001-of-00001.safetensors"}}"#,
        )
        .unwrap();
        assert_eq!(weight_bytes(&dir), Ok(17));
        std::fs::write(dir.join("model.safetensors.index.json"), "[]").unwrap();
        assert_eq!(weight_bytes(&dir), Ok(110));
        std::fs::write(
            dir.join("model.safetensors.index.json"),
            r#"{"weight_map":{"a":"model-00001-of-00001.safetensors","b":"tensors/missing.safetensors"}}"#,
        )
        .unwrap();
        assert!(matches!(weight_bytes(&dir), Err(WeightError::FileNotFound(_))));
        std::fs::write(dir.join("model.safetensors.index.json"), r#"{"weight_map":{"a":"model-00001-of-00001.safetensors","b":7}}"#).unwrap();
        assert_eq!(weight_bytes(&dir), Err(WeightError::InvalidWeightMap));
        std::fs::write(dir.join("model.safetensors.index.json"), r#"{"weight_map":{"a":"tensors"}}"#).unwrap();
        assert_eq!(weight_bytes(&dir), Err(WeightError::InvalidWeightFile));
        std::fs::write(dir.join("model.safetensors.index.json"), "{").unwrap();
        assert!(weight_bytes(&dir).is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Upstream: `cuda_memory.zig` live /proc/meminfo read (Linux only).
    #[cfg(target_os = "linux")]
    #[test]
    fn this_hosts_proc_meminfo_reads_whole_and_parses() {
        let text = match std::fs::read_to_string("/proc/meminfo") {
            Ok(t) => t,
            Err(_) => return,
        };
        assert!(meminfo(&text).is_some());
    }
}
