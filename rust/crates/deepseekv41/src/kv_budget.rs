//! The KV side of the priced memory floor: boot pool size, prompt and NVMe
//! resume prices, and admission fit.
//!
//! Port of `zig/src/families/deepseek_v41/kv/budget.zig` (551 lines) and its
//! six tests (`budget.zig:371`..`budget.zig:504`). The environment readers are
//! kept as explicit parsers plus `std::env` wrappers; `/proc/meminfo` is read
//! only on Linux.

use tensorfold_core::session_pool::{Layout as PoolLayout, Pool};

#[cfg(test)]
use crate::kv_layout::Layout;

/// Upstream: `budget.zig:6  pub const GiB`.
pub const GIB: f64 = (1u64 << 30) as f64;

/// A slot's bounded state outside the pool: 43 SWA rings x 256 x 584, 3
/// ratio-2 carries, Engram lookback, DSpark taps.
///
/// Upstream: `budget.zig:9  pub const slot_bytes`.
pub const SLOT_BYTES: u64 = 43 * 256 * 584 + 3 * 1024 * 4 + 3 * 4 + 3 * 5120 * 2 * 128;

/// Upstream: `budget.zig:11  pub const Knobs`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Knobs {
    /// `TF_DSV41_PREFILL_ROWS` and `TF_DSV41_INDEX_BUDGET_MIB`
    pub prefill_rows: u32,
    pub index_budget_mib: u32,
    /// fitted prefill price terms
    pub pf_chunk_gib: f64,
    pub pf_host_gib: f64,
    pub pf_other_gib: f64,
    pub pf_index_gib: f64,
    pub index_positions: u64,
    /// split KV's union receive cap (`TF_DSV41_KV_SPLIT_UNION_MIB`); 0 when
    /// unsplit
    pub union_cap: u64,
    /// the NVMe tier's staging set: a streamed park's or restore's whole host
    /// transient
    pub staging_bytes: u64,
    pub hard_gib: f64,
    pub target_gib: f64,
}

impl Default for Knobs {
    fn default() -> Self {
        Knobs {
            prefill_rows: 2048,
            index_budget_mib: 256,
            pf_chunk_gib: 0.533,
            pf_host_gib: 0.6,
            pf_other_gib: 0.0,
            pf_index_gib: 1.067,
            index_positions: 32768,
            union_cap: 0,
            staging_bytes: 128 << 20,
            hard_gib: 4.0,
            target_gib: 5.0,
        }
    }
}

/// A rank's boot budget in GiB: what is allocated before the pool, and what
/// must stay free.
///
/// Upstream: `budget.zig:30  pub const Boot`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Boot {
    pub available: f64,
    pub weights: f64,
    pub slots: u32,
    /// the planned workspace (graphs 1.2, prefill 1.3, select 0.25, drafting
    /// 0.35, slack 0.9)
    pub workspace: f64,
    pub runtime: f64,
    /// the RAM tier's bounded state (`TF_DSV41_SESSION_RAM_MIB`)
    pub session_ram: f64,
}

impl Boot {
    /// Upstream: `budget.zig:40  pub fn fixed`.
    #[must_use]
    pub fn fixed(&self, k: &Knobs) -> f64 {
        let rings = f64::from(self.slots) * SLOT_BYTES as f64 / GIB;
        let staging = k.staging_bytes as f64 / GIB;
        let unions = 1.5 * k.union_cap as f64 / GIB;
        self.weights + rings + self.workspace + self.runtime + self.session_ram + staging + unions
    }

    /// The floor left with a pool of `pool_bytes`: under the hard floor the
    /// boot refuses.
    ///
    /// Upstream: `budget.zig:48  pub fn floor`.
    #[must_use]
    pub fn floor(&self, k: &Knobs, pool_bytes: u64) -> f64 {
        self.available - self.fixed(k) - pool_bytes as f64 / GIB
    }

    /// The most pool tokens keeping the hard floor, in whole pages, a multiple
    /// of world pages (split residues).
    ///
    /// Upstream: `budget.zig:53  pub fn poolTokens`.
    #[must_use]
    pub fn pool_tokens(&self, k: &Knobs, layout: &PoolLayout<'_>, world: u32) -> u64 {
        let spare = self.available - self.fixed(k) - k.hard_gib;
        if spare <= 0.0 {
            return 0;
        }
        let per_page = f64::from(layout.page);
        let page_bytes = layout.bytes_per_token(world) * per_page;
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let pages = (spare * GIB / page_bytes).floor() as u64;
        pages / u64::from(world) * u64::from(world) * u64::from(layout.page)
    }
}

/// A prompt's prefill transient in bytes: once (the window's buffers) and
/// index (grows to `index_positions`).
///
/// Upstream: `budget.zig:64  pub const Price`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Price {
    pub once: u64,
    pub index: u64,
    pub start: u64,
    pub end: u64,
}

impl Price {
    /// Upstream: `budget.zig:70  pub fn total`.
    #[must_use]
    pub fn total(&self) -> u64 {
        self.once + self.index
    }

    /// What has not materialised at `done` tokens (the floor's reservation for
    /// a prompt still prefilling).
    ///
    /// Upstream: `budget.zig:75  pub fn outstanding`.
    #[must_use]
    pub fn outstanding(&self, done: u64) -> u64 {
        if self.total() == 0 {
            return 0;
        }
        let once = if done <= self.start { self.once } else { 0 };
        let span = self.end - self.start;
        let left = self.end.saturating_sub(done.max(self.start));
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let idx = if span > 0 {
            (self.index as f64 * left as f64 / span as f64) as u64
        } else {
            0
        };
        once + idx
    }
}

/// Prefilling prompt tokens `[cached, n - 1)`, plus split KV's union buffers
/// (receive cap + half for the send).
///
/// Upstream: `budget.zig:85  pub fn prefillPrice`.
#[must_use]
pub fn prefill_price(k: &Knobs, n: u64, cached: u64) -> Price {
    let todo = n.saturating_sub(1).saturating_sub(cached);
    if todo == 0 {
        return Price::default();
    }
    let w = f64::from(k.prefill_rows.min(u32::try_from(todo).unwrap_or(u32::MAX))) / 2048.0;
    let mut once = (k.pf_chunk_gib + k.pf_host_gib) * w + k.pf_other_gib;
    once += 1.5 * k.union_cap as f64 / GIB;
    let end = (n - 1).min(k.index_positions);
    let share = end.saturating_sub(cached) as f64 / k.index_positions as f64;
    let index = k.pf_index_gib * f64::from(k.index_budget_mib) / 256.0 * share;
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    Price {
        once: (once * GIB) as u64,
        index: (index * GIB) as u64,
        start: cached,
        end: cached.max(end),
    }
}

/// An NVMe resume's host transient: the staging set (streamed), or nothing
/// when the bytes are already in host memory.
///
/// Upstream: `budget.zig:98  pub fn restorePrice`.
#[must_use]
pub fn restore_price(k: &Knobs, from_disk: bool) -> u64 {
    if from_disk { k.staging_bytes } else { 0 }
}

/// Upstream: `budget.zig:102  pub const Verdict`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verdict {
    Admit,
    WaitPages,
    WaitMemory,
}

/// Upstream: `budget.zig:104  pub const Ask`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Ask {
    /// pages the request needs reserved (prompt + reply + slack) less those a
    /// RAM resume shares
    pub pages: u32,
    /// the prompt's price, an NVMe resume's price, and what admitted prompts
    /// have not materialised yet
    pub price: u64,
    pub restore: u64,
    pub outstanding: u64,
}

/// May a request start: pages from any residue, and every rank's `usable`
/// less the transient at the hard floor.
///
/// Upstream: `budget.zig:114  pub fn admit`.
#[must_use]
pub fn admit(k: &Knobs, pool: &Pool<'_>, ask: Ask, usable: &[u64]) -> (Verdict, u32) {
    if pool.book.available() < ask.pages {
        return (Verdict::WaitPages, 0);
    }
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let want = ask.price + ask.restore + ask.outstanding + (k.hard_gib * GIB) as u64;
    let mut tight: usize = 0;
    for (r, u) in usable.iter().enumerate() {
        if *u < usable[tight] {
            tight = r;
        }
    }
    if usable[tight] < want {
        return (Verdict::WaitMemory, tight as u32);
    }
    (Verdict::Admit, tight as u32)
}

// -- the measured boot check -------------------------------------------------

/// The environment parser's refusal.
///
/// Upstream: `InvalidEnvironment` from `sys.environment`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EnvError {
    InvalidEnvironment,
}

impl std::fmt::Display for EnvError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("InvalidEnvironment")
    }
}

impl std::error::Error for EnvError {}

/// A rank's measured GiB terms: boot growth past the check less the pool, and
/// the worst serving dip below idle.
///
/// Upstream: `budget.zig:128  pub const Serve`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Serve {
    pub growth: f64,
    pub dip: f64,
}

impl Serve {
    /// Measured: rank 0 (head) 1.9 / 4.9, every other rank 1.7 / 4.2.
    ///
    /// Upstream: `budget.zig:133  pub fn measured`.
    #[must_use]
    pub fn measured(rank: u32) -> Serve {
        if rank == 0 {
            Serve { growth: 1.9, dip: 4.9 }
        } else {
            Serve { growth: 1.7, dip: 4.2 }
        }
    }

    /// The rank's terms overridden by `TF_DSV41_BOOT_GROWTH_GIB` /
    /// `TF_DSV41_SERVE_DIP_GIB` (null or blank: measured).
    ///
    /// Upstream: `budget.zig:138  pub fn withOverrides`.
    ///
    /// # Errors
    /// [`EnvError::InvalidEnvironment`] for a negative or non-numeric value.
    pub fn with_overrides(rank: u32, growth: Option<&str>, dip: Option<&str>) -> std::result::Result<Serve, EnvError> {
        let m = Serve::measured(rank);
        Ok(Serve {
            growth: env_f64(growth, m.growth)?,
            dip: env_f64(dip, m.dip)?,
        })
    }

    /// Upstream: `budget.zig:143  pub fn fromEnv`.
    ///
    /// # Errors
    /// As [`Serve::with_overrides`].
    pub fn from_env(rank: u32) -> std::result::Result<Serve, EnvError> {
        let g = std::env::var(GROWTH_ENV).ok();
        let d = std::env::var(DIP_ENV).ok();
        Serve::with_overrides(rank, g.as_deref(), d.as_deref())
    }
}

/// Zig's dip below idle (`TF_DSV41_SERVE_DIP_GIB` unset): 2 x 1M then 4 x 740K
/// measured 2.48 (rank 1), 1.1 (rank 0).
///
/// Upstream: `budget.zig:149  pub const zig_dip_gib`.
pub const ZIG_DIP_GIB: f64 = 3.0;

/// Zig's terms before the pool: `TF_DSV41_BOOT_GROWTH_GIB` (unset 0) and
/// `TF_DSV41_SERVE_DIP_GIB`.
///
/// Upstream: `budget.zig:152  pub fn zigFromEnv`.
///
/// # Errors
/// [`EnvError::InvalidEnvironment`].
pub fn zig_from_env() -> std::result::Result<Serve, EnvError> {
    let g = std::env::var(GROWTH_ENV).ok();
    let d = std::env::var(DIP_ENV).ok();
    Ok(Serve { growth: env_f64(g.as_deref(), 0.0)?, dip: env_f64(d.as_deref(), ZIG_DIP_GIB)? })
}

/// The measured check at the end of boot (GiB): whether the worst point keeps
/// the floor, and what the boot took.
///
/// Upstream: `budget.zig:157  pub const AfterBoot`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AfterBoot {
    pub ok: bool,
    /// what the boot took after the check besides the pool (plan, forms, rows,
    /// drafter, sampler)
    pub growth: f64,
    /// the worst serving point: idle less the dip
    pub worst: f64,
    /// the pool's tokens that would leave the worst point at the hard floor
    /// (0: none)
    pub largest: u64,
}

/// The measured check: `idle - post-boot reserve - dip >= the hard floor`
/// (`growth = at the check - pool - now`, logged).
///
/// Upstream: `budget.zig:168  pub fn afterBoot`.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn after_boot(
    at_check: f64,
    pool_gib: f64,
    idle: f64,
    reserve: f64,
    dip: f64,
    hard: f64,
    pool_tokens: u64,
    bytes_a_token: f64,
) -> AfterBoot {
    let worst = idle - reserve - dip;
    let room_tokens = (worst - hard) * GIB / bytes_a_token.max(1.0);
    let largest = pool_tokens as f64 + room_tokens;
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let largest = if largest > 0.0 { largest.floor() as u64 } else { 0 };
    AfterBoot { ok: worst >= hard, growth: at_check - pool_gib - idle, worst, largest }
}

/// `TF_DSV41_POST_BOOT_GIB` (unset 0): post-boot one-time cost (graphs, held
/// sessions; ~1.5 GiB measured), not dip.
///
/// Upstream: `budget.zig:176  pub const reserve_env`.
pub const RESERVE_ENV: &str = "TF_DSV41_POST_BOOT_GIB";

/// Upstream: `budget.zig:178  pub fn reserveFromEnv`.
///
/// # Errors
/// [`EnvError::InvalidEnvironment`].
pub fn reserve_from_env() -> std::result::Result<f64, EnvError> {
    let r = std::env::var(RESERVE_ENV).ok();
    env_f64(r.as_deref(), 0.0)
}

/// Upstream: `budget.zig:182  pub const growth_env`.
pub const GROWTH_ENV: &str = "TF_DSV41_BOOT_GROWTH_GIB";
/// Upstream: `budget.zig:183  pub const dip_env`.
pub const DIP_ENV: &str = "TF_DSV41_SERVE_DIP_GIB";
/// Upstream: `budget.zig:184  pub const measured_env`.
pub const MEASURED_ENV: &str = "TF_DSV41_BOOT_MEASURED";

/// The float environment row: null or blank is `default`; a negative,
/// non-numeric or non-finite value is refused (upstream
/// `sys.environment.value(f64, ...)`).
fn env_f64(raw: Option<&str>, default: f64) -> std::result::Result<f64, EnvError> {
    let Some(text) = raw.map(str::trim).filter(|t| !t.is_empty()) else {
        return Ok(default);
    };
    let v: f64 = text.parse().map_err(|_| EnvError::InvalidEnvironment)?;
    if !v.is_finite() || v < 0.0 {
        return Err(EnvError::InvalidEnvironment);
    }
    Ok(v)
}

/// `TF_DSV41_BOOT_MEASURED`: 0 / off / no / false, 1 / on / yes / true,
/// anything else auto.
///
/// Upstream: `budget.zig:191  pub const Mode`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Auto,
    On,
    Off,
}

/// Upstream: `budget.zig:193  pub fn parseMode`.
#[must_use]
pub fn parse_mode(raw: Option<&str>) -> Mode {
    let Some(text) = raw else {
        return Mode::Auto;
    };
    match text.trim().to_ascii_lowercase().as_str() {
        "0" | "off" | "no" | "false" => Mode::Off,
        "1" | "on" | "yes" | "true" => Mode::On,
        _ => Mode::Auto,
    }
}

/// Upstream: `budget.zig:197  pub fn modeFromEnv`.
#[must_use]
pub fn mode_from_env() -> Mode {
    let raw = std::env::var(MEASURED_ENV).ok();
    parse_mode(raw.as_deref())
}

/// The measured check runs if forced, else where the GPU is integrated or its
/// memory within 15 % of host MemTotal.
///
/// Upstream: `budget.zig:202  pub fn measuredApplies`.
#[must_use]
pub fn measured_applies(mode: Mode, integrated: bool, device_total: u64, host_total: u64) -> bool {
    if mode == Mode::Off {
        return false;
    }
    let d = device_total as f64;
    let h = host_total as f64;
    let shared = integrated || (h > 0.0 && (d - h).abs() < 0.15 * h);
    shared || mode == Mode::On
}

/// `/proc/meminfo`'s MemTotal and MemAvailable in bytes.
///
/// Upstream: `budget.zig:211  pub const MemInfo`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemInfo {
    pub total: u64,
    pub available: u64,
}

/// Upstream: `budget.zig:220` `error.BadMeminfo` / `budget.zig:231`
/// `error.NoMeminfo`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MemInfoError {
    BadMeminfo,
    NoMeminfo,
}

impl std::fmt::Display for MemInfoError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            MemInfoError::BadMeminfo => "BadMeminfo",
            MemInfoError::NoMeminfo => "NoMeminfo",
        })
    }
}

impl std::error::Error for MemInfoError {}

/// Upstream: `budget.zig:213  pub fn parseMeminfo`.
///
/// # Errors
/// [`MemInfoError::BadMeminfo`] when a matching line has no number or either
/// field is missing.
pub fn parse_meminfo(text: &str) -> std::result::Result<MemInfo, MemInfoError> {
    let mut m = MemInfo { total: 0, available: 0 };
    let mut seen: u8 = 0;
    for line in text.split('\n') {
        let dst = if line.starts_with("MemTotal:") {
            &mut m.total
        } else if line.starts_with("MemAvailable:") {
            &mut m.available
        } else {
            continue;
        };
        let rest = line.split_once(':').map_or("", |(_, r)| r);
        let first = rest.split(' ').find(|t| !t.is_empty()).ok_or(MemInfoError::BadMeminfo)?;
        let kb: u64 = first.parse().map_err(|_| MemInfoError::BadMeminfo)?;
        *dst = kb.checked_mul(1024).ok_or(MemInfoError::BadMeminfo)?;
        seen += 1;
    }
    if seen < 2 {
        return Err(MemInfoError::BadMeminfo);
    }
    Ok(m)
}

/// Upstream: `budget.zig:227  pub fn meminfo`.
///
/// # Errors
/// [`MemInfoError::NoMeminfo`] when `/proc/meminfo` cannot be read.
pub fn meminfo() -> std::result::Result<MemInfo, MemInfoError> {
    let text = std::fs::read_to_string("/proc/meminfo").map_err(|_| MemInfoError::NoMeminfo)?;
    parse_meminfo(&text)
}

/// MemAvailable now in bytes: what the engine measures at the check (after
/// the weights, before the pool).
///
/// Upstream: `budget.zig:238  pub fn memAvailable`.
///
/// # Errors
/// [`MemInfoError`] from [`meminfo`].
pub fn mem_available() -> std::result::Result<u64, MemInfoError> {
    Ok(meminfo()?.available)
}

/// A rank's pool bytes for `tokens` (whole rows a family, the split families'
/// rows / W).
///
/// Upstream: `budget.zig:243  pub fn poolBytes`.
#[must_use]
pub fn pool_bytes(layout: &PoolLayout<'_>, world: u32, tokens: u64) -> u64 {
    let mut b: u64 = 0;
    for f in layout.families {
        b += u64::from(f.row_bytes) * (tokens / u64::from(f.ratio))
            / u64::from(if f.split && world > 1 { world } else { 1 });
    }
    b
}

/// Bytes a token: a 1M-token pool's bytes / 2^20 (1,790 replicated, 1,060
/// split over two ranks).
///
/// Upstream: `budget.zig:250  pub fn tokenBytes`.
#[must_use]
pub fn token_bytes(layout: &PoolLayout<'_>, world: u32) -> f64 {
    pool_bytes(layout, world, 1 << 20) as f64 / f64::from(1u32 << 20)
}

/// What the check measured: MemAvailable at the check (GiB) and the rank's
/// terms.
///
/// Upstream: `budget.zig:255  pub const Measured`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Measured {
    pub rank: u32,
    pub avail_gib: f64,
    pub terms: Serve,
    /// bytes of the pool the display carveout will hold
    /// (`TF_CUDA_CARVEOUT=1`): outside MemAvailable, so not charged
    pub carved: u64,
}

/// Upstream: `budget.zig:263  pub const Result`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Result {
    pub rank: u32,
    pub ok: bool,
    /// the predicted worst MemAvailable while serving (GiB)
    pub worst: f64,
    pub avail_gib: f64,
    pub pool_tokens: u64,
    pub pool_gib: f64,
    /// the part of `pool_gib` in the display carveout; the floor is charged
    /// `pool_gib` less it
    pub carved_gib: f64,
    pub bytes_a_token: f64,
    pub split: bool,
    pub growth: f64,
    pub dip: f64,
    pub hard: f64,
    /// the largest pool that fits (room / bytes a token, floored), and the
    /// same in whole pages of every residue
    pub largest: u64,
    pub largest_paged: u64,
}

impl Result {
    /// `form` with the carveout's GiB when it holds part of the pool, else
    /// nothing.
    ///
    /// Upstream: `budget.zig:297  fn held`.
    fn held(&self, ok_form: bool) -> String {
        if self.carved_gib <= 0.0 {
            String::new()
        } else if ok_form {
            format!(", {:.2} GiB of it in the display carveout", self.carved_gib)
        } else {
            format!(" ({:.2} GiB of it in the display carveout)", self.carved_gib)
        }
    }

    /// The refusal (or the report on a pass).
    ///
    /// Upstream: `budget.zig:283  pub fn message` (into an owned `String` here).
    #[must_use]
    pub fn message(&self) -> String {
        if self.ok {
            let split = if self.split { ", split KV" } else { "" };
            let held = self.held(true);
            format!(
                "rank {} pool {} tokens = {:.2} GiB ({:.0} B a token{}{}); predicted worst MemAvailable {:.2} GiB (hard floor {})",
                self.rank,
                grouped(self.pool_tokens),
                self.pool_gib,
                self.bytes_a_token,
                split,
                held,
                self.worst,
                py_float(self.hard),
            )
        } else {
            let held = self.held(false);
            format!(
                "rank {}: a {:.2} GiB pool{} leaves {:.2} GiB at the worst measured serving point (MemAvailable {:.2} now - boot growth {:.2} - serving dip {:.2}), under the {} GiB hard floor (TF_DSV41_FLOOR_HARD_GIB); the largest pool that fits: {} tokens ({} in whole pages; TF_DSV41_POOL_TOKENS; {} / {} override the measured terms)",
                self.rank,
                self.pool_gib,
                held,
                self.worst,
                self.avail_gib,
                self.growth,
                self.dip,
                py_float(self.hard),
                grouped(self.largest),
                grouped(self.largest_paged),
                GROWTH_ENV,
                DIP_ENV,
            )
        }
    }
}

/// The largest pool the terms leave room for: `max(0, avail - growth - dip -
/// hard)` GiB / bytes a token, floored.
///
/// Upstream: `budget.zig:304  pub fn largestPool`.
#[must_use]
pub fn largest_pool(avail_gib: f64, terms: Serve, hard_gib: f64, bytes_a_token: f64) -> u64 {
    let room = (avail_gib - terms.growth - terms.dip - hard_gib).max(0.0);
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    {
        (room * GIB / bytes_a_token).floor() as u64
    }
}

/// The predicted worst MemAvailable (GiB) with a pool of `pool_gib`.
///
/// Upstream: `budget.zig:310  pub fn worstAt`.
#[must_use]
pub fn worst_at(avail_gib: f64, pool_gib: f64, terms: Serve) -> f64 {
    avail_gib - pool_gib - terms.growth - terms.dip
}

/// Load-time check: `MemAvailable - pool (split-aware, less what the carveout
/// holds) - growth - worst dip >= hard floor`.
///
/// Upstream: `budget.zig:315  pub fn serveCheck`.
#[must_use]
pub fn serve_check(
    k: &Knobs,
    m: &Measured,
    layout: &PoolLayout<'_>,
    world: u32,
    pool_tokens: u64,
) -> Result {
    let per = token_bytes(layout, world);
    let bytes = pool_bytes(layout, world, pool_tokens);
    let pool_gib = bytes as f64 / GIB;
    let carved_gib = m.carved.min(bytes) as f64 / GIB;
    let worst = worst_at(m.avail_gib, pool_gib - carved_gib, m.terms);
    let mut split = false;
    for f in layout.families {
        split = split || (f.split && world > 1);
    }
    // the carveout's bytes are room the device part of a larger pool does not
    // use
    let largest = largest_pool(m.avail_gib + carved_gib, m.terms, k.hard_gib, per);
    let step = u64::from(layout.page) * if split { u64::from(world) } else { 1 };
    Result {
        rank: m.rank,
        ok: worst >= k.hard_gib,
        worst,
        avail_gib: m.avail_gib,
        pool_tokens,
        pool_gib,
        carved_gib,
        bytes_a_token: per,
        split,
        growth: m.terms.growth,
        dip: m.terms.dip,
        hard: k.hard_gib,
        largest,
        largest_paged: largest / step * step,
    }
}

/// `n` with thousands separators.
///
/// Upstream: `budget.zig:345  fn grouped`.
#[must_use]
pub fn grouped(n: u64) -> String {
    let d = n.to_string();
    let mut out = String::with_capacity(d.len() + d.len() / 3);
    for (i, ch) in d.chars().enumerate() {
        if i > 0 && (d.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(ch);
    }
    out
}

/// A float as the refusal message prints the hard floor (4.0, 4.5).
///
/// Upstream: `budget.zig:361  fn pyFloat`.
#[must_use]
pub fn py_float(v: f64) -> String {
    let s = format!("{v}");
    if s.contains('.') || s.contains('e') || s.contains('n') {
        s
    } else {
        format!("{s}.0")
    }
}

/// The hard floor's only environment reader, shared by boot, prefill, graph
/// capture and admission.
///
/// Upstream: `budget.zig:540  pub fn hardFloorGiB`.
///
/// # Errors
/// [`EnvError::InvalidEnvironment`].
pub fn hard_floor_gib() -> std::result::Result<f64, EnvError> {
    let r = std::env::var("TF_DSV41_FLOOR_HARD_GIB").ok();
    env_f64(r.as_deref(), 4.0)
}

/// Upstream: `budget.zig:544  pub fn workspaceFloorGiB`.
///
/// # Errors
/// [`EnvError::InvalidEnvironment`].
pub fn workspace_floor_gib() -> std::result::Result<f64, EnvError> {
    let r = std::env::var("TF_DSV41_PF_WS_FLOOR_GIB").ok();
    env_f64(r.as_deref(), hard_floor_gib()?)
}

/// The pool boot check uses the startup validator's space trim and named
/// refusal.
///
/// Upstream: `budget.zig:549  pub fn targetFloorGiB`.
///
/// # Errors
/// [`EnvError::InvalidEnvironment`].
pub fn target_floor_gib(hard: f64) -> std::result::Result<f64, EnvError> {
    let r = std::env::var("TF_DSV41_FLOOR_GIB").ok();
    env_f64(r.as_deref(), 5.0f64.max(hard))
}

/// Port-added helper used only by the tests: a layout's pool view over a
/// local family list.
#[cfg(test)]
fn pool_of(layout: &Layout) -> (Vec<tensorfold_core::session_pool::Family<'_>>, u32) {
    (layout.families(), layout.opts.page)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kv_layout::{Layout as KvLayout, Options, Release};
    use tensorfold_core::session_pool::{Family, Pool};

    /// Mirrors `budget.zig:371`: the boot budget: the reference's pool cap,
    /// its second form's, and split KV's pool from the same memory.
    #[test]
    fn the_boot_budget_pool_cap_and_split_pool() {
        let l = KvLayout::from_config(&Release::new(), Options::default()).unwrap();
        let (lf, lp) = pool_of(&l);
        let lpool = KvLayout::pool_with(&lf, lp);
        let k = Knobs { staging_bytes: 0, ..Knobs::default() };
        // a 99.48 GiB-weights boot refuses pools above 3.23 GiB = 1.94M tokens
        let boot = Boot {
            available: 112.0,
            weights: 99.48,
            slots: 4,
            workspace: 4.0,
            runtime: 1.0,
            session_ram: 0.25,
        };
        let t = boot.pool_tokens(&k, &lpool, 1);
        assert!(t > 1_930_000 && t < 1_945_000, "t={t}");
        assert!(boot.floor(&k, t * 1790) >= 4.0);
        // split KV over two ranks holds 1,790 / 1,060 times the tokens (less
        // the union buffers it prices)
        let s = KvLayout::from_config(&Release::new(), Options { split: true, ..Options::default() }).unwrap();
        let (sf, sp) = pool_of(&s);
        let spool = KvLayout::pool_with(&sf, sp);
        let ks = Knobs { staging_bytes: 0, union_cap: 128 << 20, ..Knobs::default() };
        let ts = boot.pool_tokens(&ks, &spool, 2);
        let ratio = ts as f64 / t as f64;
        let spare = boot.available - boot.fixed(&k) - k.hard_gib;
        let want = (spare - 0.1875) / spare * 1790.0 / 1060.0; // 1.59: the union's 192 MiB comes off first
        assert!((want - ratio).abs() < 1e-3, "want={want} ratio={ratio}");
        assert_eq!(ts % (2 * 256), 0);
    }

    /// Mirrors `budget.zig:390`: prefill and restore prices, admission against
    /// both ranks and residues.
    #[test]
    fn prefill_and_restore_prices_and_admission() {
        let k = Knobs::default();
        let p = prefill_price(&k, 1_000_000, 0); // a 1M prompt is priced as a 32K one
        let p32 = prefill_price(&k, 32_769, 0);
        assert_eq!(p.total(), p32.total());
        assert!(((1.133 + 1.067) - p.total() as f64 / GIB).abs() < 1e-6);
        assert_eq!(prefill_price(&k, 100, 99).total(), 0);
        assert_eq!(p.index / 2, p.outstanding(16_384));
        let ks = Knobs { union_cap: 128 << 20, ..Knobs::default() };
        assert_eq!(prefill_price(&ks, 5000, 0).once - prefill_price(&k, 5000, 0).once, 192 << 20);
        let fams = [Family { name: "comp", ratio: 1, row_bytes: 584, split: true }];
        let pool = Pool::init(tensorfold_core::session_pool::Layout { families: &fams, page: 256 }, 16 * 256, 2, 0).unwrap();
        let g: u64 = 1 << 30;
        let ask = Ask { pages: 10, price: p.total(), restore: restore_price(&k, true), outstanding: 0 };
        assert_eq!(admit(&k, &pool, ask, &[9 * g, 8 * g]).0, Verdict::Admit);
        let r = admit(&k, &pool, ask, &[9 * g, 6 * g]); // rank 1 binds
        assert!(r.0 == Verdict::WaitMemory && r.1 == 1);
        assert_eq!(
            admit(&k, &pool, Ask { pages: 17, price: 0, ..Ask::default() }, &[9 * g, 9 * g]).0,
            Verdict::WaitPages
        );
    }

    /// Mirrors `budget.zig:411`: the measured boot check: the reference's
    /// served and middle-profile goldens.
    #[test]
    fn measured_boot_check_goldens() {
        let rl = KvLayout::from_config(&Release::new(), Options::default()).unwrap();
        let (rf, rp) = pool_of(&rl);
        let rep = KvLayout::pool_with(&rf, rp);
        let sl = KvLayout::from_config(&Release::new(), Options { split: true, ..Options::default() }).unwrap();
        let (sf, sp) = pool_of(&sl);
        let spl = KvLayout::pool_with(&sf, sp);
        assert_eq!(token_bytes(&rep, 2), 1790.0);
        assert_eq!(token_bytes(&spl, 2), 1060.0);
        let k = Knobs::default();
        let at_check = [14.0f64, 12.9]; // MemAvailable at load_check, head / worker
        for (r, &avail) in at_check.iter().enumerate() {
            let m = Measured { rank: r as u32, avail_gib: avail, terms: Serve::measured(r as u32), carved: 0 };
            let served = serve_check(&k, &m, &rep, 2, 1_400_000); // replicated 1.4M
            let mid = serve_check(&k, &m, &spl, 2, 3_000_000); // the middle profile: split 3.0M
            assert!(served.ok && mid.ok);
            let want_served = if r == 0 { 4.866_105_628_013_61 } else { 4.666_105_628_013_612 };
            let want_mid = if r == 0 { 4.238_394_212_722_778 } else { 4.038_394_212_722_779 };
            assert!((served.worst - want_served).abs() < 1e-12, "served {}", served.worst);
            assert!((mid.worst - want_mid).abs() < 1e-12, "mid {}", mid.worst);
            assert!(!serve_check(&k, &m, &rep, 2, 2_200_000).ok); // replicated 2.2M
            assert!(!serve_check(&k, &m, &spl, 2, 3_500_000).ok); // split 3.5M
        }
        let w = Measured { rank: 1, avail_gib: 12.9, terms: Serve::measured(1), carved: 0 };
        let refused = serve_check(&k, &w, &spl, 2, 3_500_000);
        assert!((refused.worst - 3.544_793_248_176_574_7).abs() < 1e-12);
        assert_eq!(refused.largest, 3_038_891); // int(3.0 GiB / 1,060)
        assert_eq!(refused.largest_paged, 3_038_720); // 5,935 x 512
        assert!(serve_check(&k, &w, &spl, 2, refused.largest_paged).ok);
        assert!(!serve_check(&k, &w, &spl, 2, refused.largest_paged + 512).ok);
        let msg = refused.message();
        assert!(
            msg.contains("rank 1: a 3.46 GiB pool leaves 3.54 GiB at the worst measured serving point (MemAvailable 12.90 now - boot growth 1.70 - serving dip 4.20), under the 4.0 GiB hard floor"),
            "{msg}"
        );
        assert!(msg.contains("the largest pool that fits: 3,038,891 tokens"), "{msg}");
        let rr = serve_check(&k, &w, &rep, 2, 2_200_000);
        assert_eq!(rr.largest, 1_799_567);
        assert_eq!(rr.largest_paged, 1_799_424);
        assert!(rr.message().contains("hard floor"));
        let ok = serve_check(&k, &w, &spl, 2, 3_000_000).message();
        assert_eq!(
            ok,
            "rank 1 pool 3,000,000 tokens = 2.96 GiB (1060 B a token, split KV); predicted worst MemAvailable 4.04 GiB (hard floor 4.0)"
        );
        // a nothing-fits rank: no room, no pool
        assert_eq!(largest_pool(8.0, Serve::measured(1), 4.0, 1060.0), 0);
    }

    /// Mirrors `budget.zig:451`: the measured boot check charges the pool less
    /// what the display carveout holds.
    #[test]
    fn carveout_is_not_charged() {
        let sl = KvLayout::from_config(&Release::new(), Options { split: true, ..Options::default() }).unwrap();
        let (sf, sp) = pool_of(&sl);
        let spl = KvLayout::pool_with(&sf, sp);
        let k = Knobs::default();
        // the refused worker above (split 3.5M, worst 3.54): 1 GiB of its pool
        // in the carveout lifts the worst point 1 GiB
        let r = serve_check(
            &k,
            &Measured { rank: 1, avail_gib: 12.9, terms: Serve::measured(1), carved: 1 << 30 },
            &spl,
            2,
            3_500_000,
        );
        assert!(r.ok);
        assert!((r.worst - (3.544_793_248_176_574_7 + 1.0)).abs() < 1e-12);
        assert_eq!(r.carved_gib, 1.0);
        assert_eq!(r.largest, 4_051_855); // int(4.0 GiB / 1,060)
        assert!(r.message().contains("(1060 B a token, split KV, 1.00 GiB of it in the display carveout)"), "{}", r.message());
        // a carveout larger than the pool holds all of it: nothing is charged
        let all = serve_check(
            &k,
            &Measured { rank: 1, avail_gib: 12.9, terms: Serve::measured(1), carved: 64 << 30 },
            &spl,
            2,
            3_500_000,
        );
        assert_eq!(all.pool_gib, all.carved_gib);
        assert!((all.worst - (12.9 - 1.7 - 4.2)).abs() < 1e-12);
        // a refusal names the carved part
        let tight = serve_check(
            &k,
            &Measured { rank: 1, avail_gib: 9.0, terms: Serve::measured(1), carved: 1 << 30 },
            &spl,
            2,
            3_500_000,
        );
        assert!(!tight.ok);
        assert!(tight.message().contains("a 3.46 GiB pool (1.00 GiB of it in the display carveout) leaves"), "{}", tight.message());
    }

    /// Mirrors `budget.zig:473`: the measured check's knobs: growth / dip
    /// overrides, `TF_DSV41_BOOT_MEASURED`, MemAvailable.
    #[test]
    fn knobs_overrides_mode_and_meminfo() {
        let sl = KvLayout::from_config(&Release::new(), Options { split: true, ..Options::default() }).unwrap();
        let (sf, sp) = pool_of(&sl);
        let spl = KvLayout::pool_with(&sf, sp);
        let k = Knobs::default();
        // TF_DSV41_SERVE_DIP_GIB=3.0: split 3.5M passes on the worker
        let t = Serve::with_overrides(1, None, Some("3.0")).unwrap();
        assert_eq!(t, Serve { growth: 1.7, dip: 3.0 });
        assert!(serve_check(&k, &Measured { rank: 1, avail_gib: 12.9, terms: t, carved: 0 }, &spl, 2, 3_500_000).ok);
        assert!((worst_at(12.9, 2.0, t) - (12.9 - 2.0 - 1.7 - 3.0)).abs() < 1e-12);
        assert_eq!(Serve::with_overrides(0, Some(" 2.5 "), Some("")).unwrap(), Serve { growth: 2.5, dip: 4.9 });
        assert_eq!(Serve::with_overrides(7, None, None).unwrap(), Serve::measured(7));
        assert_eq!(Serve::with_overrides(1, Some("-1"), None), Err(EnvError::InvalidEnvironment));
        assert_eq!(Serve::with_overrides(1, None, Some("lots")), Err(EnvError::InvalidEnvironment));
        // when it applies: forced, integrated, or device memory within 15 % of
        // the host's
        assert_eq!(parse_mode(Some(" OFF")), Mode::Off);
        assert_eq!(parse_mode(Some("True")), Mode::On);
        assert_eq!(parse_mode(None), Mode::Auto);
        assert_eq!(parse_mode(Some("maybe")), Mode::Auto);
        let g: u64 = 1 << 30;
        assert!(measured_applies(Mode::Auto, true, 0, 121 * g));
        assert!(measured_applies(Mode::Auto, false, 119 * g, 121 * g)); // GB10 without the integrated flag
        assert!(!measured_applies(Mode::Auto, false, 96 * g, 1024 * g)); // a discrete card
        assert!(measured_applies(Mode::On, false, 96 * g, 1024 * g));
        assert!(!measured_applies(Mode::Off, true, 121 * g, 121 * g));
        let mi = parse_meminfo("MemTotal:       126877032 kB\nMemFree:         1000 kB\nMemAvailable:   13526528 kB\n").unwrap();
        assert_eq!(mi, MemInfo { total: 126_877_032 * 1024, available: 13_526_528 * 1024 });
        assert_eq!(parse_meminfo("MemTotal: 1 kB\n"), Err(MemInfoError::BadMeminfo));
        if cfg!(target_os = "linux") {
            assert!(mem_available().unwrap() > 0);
        }
    }

    /// Mirrors `budget.zig:504`: the Zig check: measured at the end of boot, a
    /// measured rank 1 passes, a pool 1 GiB past the largest refuses.
    #[test]
    fn zig_check_after_boot() {
        let sl = KvLayout::from_config(&Release::new(), Options { split: true, ..Options::default() }).unwrap();
        let (sf, sp) = pool_of(&sl);
        let spl = KvLayout::pool_with(&sf, sp);
        let k = Knobs::default();
        let per = token_bytes(&spl, 2);
        let pool = pool_bytes(&spl, 2, 3_000_000) as f64 / GIB;
        // a rank 1 before the pool: the reference's terms refused it; Zig's pass it
        let terms = Serve { growth: 0.0, dip: ZIG_DIP_GIB };
        let pre = serve_check(&k, &Measured { rank: 1, avail_gib: 14.94, terms, carved: 0 }, &spl, 2, 3_000_000);
        assert!(pre.ok);
        // after the boot: a measured rank 1 idle 8.70 - 3.0 dip = 5.70
        let ok = after_boot(14.94, pool, 8.70, 0.0, ZIG_DIP_GIB, k.hard_gib, 3_000_000, per);
        assert!(ok.ok);
        assert!((ok.growth - (14.94 - pool - 8.70)).abs() < 1e-9);
        assert!((ok.worst - 5.70).abs() < 1e-9);
        // the largest pool lands the worst point on the floor; 1 GiB more pool
        // refuses
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let more = (GIB / per) as u64;
        assert!(ok.largest > 3_000_000);
        let edge = ok.largest - 3_000_000;
        let over = after_boot(
            14.94,
            pool + (edge as f64 * per / GIB) + 1.0,
            8.70 - (edge as f64 * per / GIB) - 1.0,
            0.0,
            ZIG_DIP_GIB,
            k.hard_gib,
            ok.largest + more,
            per,
        );
        assert!(!over.ok);
        assert!((over.worst - 3.0).abs() < 1e-6);
        assert!(over.largest < ok.largest + more);
        // an earlier boot's idle (6.39, before the trims) refuses at the
        // measured dip
        assert!(!after_boot(14.94, pool, 6.39, 0.0, ZIG_DIP_GIB, k.hard_gib, 3_000_000, per).ok);
        // the defaults hold when the environment is unset (as upstream's test
        // assumes)
        if std::env::var(GROWTH_ENV).is_err() && std::env::var(DIP_ENV).is_err() {
            assert_eq!(zig_from_env().unwrap(), Serve { growth: 0.0, dip: ZIG_DIP_GIB });
        }
        // the reserve apart: a measured rank 1 keeps the floor (8.76 - 1.5 - 3.0
        // = 4.26); 7.33 idle not
        let r = after_boot(14.94, pool, 8.76, 1.5, ZIG_DIP_GIB, k.hard_gib, 3_000_000, per);
        assert!(r.ok);
        assert!((r.worst - 4.26).abs() < 1e-9);
        assert!((r.growth - (14.94 - pool - 8.76)).abs() < 1e-9);
        assert!(!after_boot(14.94, pool, 7.33, 1.5, ZIG_DIP_GIB, k.hard_gib, 3_000_000, per).ok);
        if std::env::var(RESERVE_ENV).is_err() {
            assert_eq!(reserve_from_env().unwrap(), 0.0);
        }
    }

    /// Port-added: the print helpers and the hard-floor readers' defaults.
    #[test]
    fn message_helpers() {
        assert_eq!(grouped(0), "0");
        assert_eq!(grouped(999), "999");
        assert_eq!(grouped(1000), "1,000");
        assert_eq!(grouped(3_038_891), "3,038,891");
        assert_eq!(py_float(4.0), "4.0");
        assert_eq!(py_float(4.5), "4.5");
    }
}
