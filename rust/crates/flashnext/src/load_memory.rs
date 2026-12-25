//! The preflight floor is checked before checkpoint buffers or shaders are
//! made.
//!
//! Port of `zig/src/families/flashnext/load_memory.zig` (321 lines) and its
//! walk (upstream's inline tests).

use crate::load_weights::Inventory;
use crate::prompt_memory as prompt;
use crate::shape::{Shape, FLASHNEXT_125B};
use crate::tfq3_files;
use std::path::Path;

const TRAINED: u64 = prompt::TRAINED as u64;
pub const TRAINED_USIZE: usize = prompt::TRAINED;
pub const GIB: u64 = 1 << 30;
pub const MARGIN: u64 = tensorfold_core::memory_policy::MARGIN;
pub const OPTIONS: &str = "raise the OS wired limit where supported, use a smaller quantization, or reduce streams/context; use --ssd-experts GIB for an exact routed-expert pool and --ple-on-ssd for bounded n-gram rows on Flash Next Metal";

/// The memory planner's refusals.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    ContextTooLong,
    Overflow,
    FlashNextMemoryShortfall,
    NoMemoryReading,
    BadLoadLimit,
    BadCacheBudget,
    Io,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::ContextTooLong => "ContextTooLong",
            Error::Overflow => "Overflow",
            Error::FlashNextMemoryShortfall => "FlashNextMemoryShortfall",
            Error::NoMemoryReading => "NoMemoryReading",
            Error::BadLoadLimit => "BadLoadLimit",
            Error::BadCacheBudget => "BadCacheBudget",
            Error::Io => "Io",
        })
    }
}

impl std::error::Error for Error {}

fn add(a: u64, b: u64) -> Result<u64, Error> {
    a.checked_add(b).ok_or(Error::Overflow)
}

fn mul(a: u64, b: u64) -> Result<u64, Error> {
    a.checked_mul(b).ok_or(Error::Overflow)
}

/// Upstream: `load_memory.zig:12  pub const Plan`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Plan {
    pub weights: u64,
    pub prompts: u64,
    pub attention: u64,
    pub states: u64,
    pub selectors: u64,
    pub keepalive: u64,
    pub reserve: u64,
}

impl Plan {
    /// Upstream: `load_memory.zig:21  pub fn total`.
    ///
    /// # Errors
    /// [`Error::Overflow`] on a total past `u64`.
    pub fn total(&self) -> Result<u64, Error> {
        let mut sum = 0u64;
        for v in [
            self.weights,
            self.prompts,
            self.attention,
            self.states,
            self.selectors,
            self.keepalive,
            self.reserve,
        ] {
            sum = add(sum, v)?;
        }
        Ok(sum)
    }
}

/// Explicit long-lived buffers, plus the shared margin for warm-up staging,
/// driver/command buffers and small metadata.
///
/// Upstream: `load_memory.zig:29  pub fn plan`.
///
/// # Errors
/// [`Error::ContextTooLong`] for a capacity outside the trained window.
pub fn plan(weights: u64, capacity: usize) -> Result<Plan, Error> {
    plan_for(weights, capacity, true)
}

/// Upstream: `load_memory.zig:33  pub fn planFor`.
///
/// # Errors
/// [`Error::ContextTooLong`] for a capacity outside the trained window.
pub fn plan_for(weights: u64, capacity: usize, second_prompt: bool) -> Result<Plan, Error> {
    plan_for_shape(FLASHNEXT_125B, true, weights, capacity, second_prompt)
}

/// Upstream: `load_memory.zig:37  pub fn planForShape`.
///
/// # Errors
/// [`Error::ContextTooLong`] for a capacity outside the shape's window.
pub fn plan_for_shape(
    s: Shape,
    has_mtp: bool,
    weights: u64,
    capacity: usize,
    second_prompt: bool,
) -> Result<Plan, Error> {
    if capacity < prompt::PMAX as usize || capacity > s.max_context() || capacity % 4 != 0 {
        return Err(Error::ContextTooLong);
    }
    let cap: u64 = capacity as u64;
    let planes: u64 = 1 + u64::from(second_prompt);
    let attn_layers = s.attention_layer_count(has_mtp) as u64;
    let lin_layers = s.linear_layers() as u64;
    let kv_per_tok = add(
        s.kv_layer_bytes_per_token() as u64,
        s.pooled_bytes_per_block() as u64 / 4,
    )?;
    let state_row = add(s.cs_row_bytes() as u64, s.so_row_bytes() as u64)?;
    let attention = mul(mul(attn_layers, cap)?, kv_per_tok)?;
    let states = mul(mul(lin_layers, 1 + 16 + 4)?, state_row)?;
    let selectors = add(
        add(
            mul(planes, selector_for(attn_layers, prompt::PMAX, cap)?)?,
            selector_for(attn_layers, 16, cap)?,
        )?,
        2 * (16 * cap + 16 * 2051 * 4 + 4096),
    )?;
    Ok(Plan {
        weights,
        prompts: mul(planes, prompt::bytes_for(s))?,
        attention,
        states,
        selectors,
        keepalive: 64,
        reserve: MARGIN,
    })
}

fn selector_for(attn_layers: u64, rows: u64, cap: u64) -> Result<u64, Error> {
    let trained_window = TRAINED / 4;
    let most = mul(prompt::PMAX, trained_window)?
        .max(16 * (cap / 4));
    let scores = mul(mul(rows, cap / 4)?.min(most), 4)?;
    let rows_terms = add(
        mul(rows, 2051 * 4)?,
        mul(4, (rows * 4).max(64))?,
    )?;
    add(add(add(scores, rows_terms)?, attn_layers * 256)?, 5 * 64)
}

/// Upstream: `load_memory.zig:56  pub fn minimum`.
///
/// # Errors
/// As [`plan`] and [`Plan::total`].
pub fn minimum(weights: u64, capacity: usize) -> Result<u64, Error> {
    plan(weights, capacity)?.total()
}

/// Upstream: `load_memory.zig:60  pub fn minimumForShape`.
///
/// # Errors
/// As [`plan_for_shape`] and [`Plan::total`].
pub fn minimum_for_shape(
    s: Shape,
    has_mtp: bool,
    weights: u64,
    capacity: usize,
) -> Result<u64, Error> {
    plan_for_shape(s, has_mtp, weights, capacity, true)?.total()
}

/// A device whose working-set ceiling the admission checks.
pub trait WorkingSet {
    fn max_working_set(&self) -> u64;
}

/// Upstream: `load_memory.zig:64  pub fn admit`.
///
/// # Errors
/// [`Error::FlashNextMemoryShortfall`] when the floor exceeds the device.
pub fn admit<D: WorkingSet>(device: &D, weights: u64, capacity: usize) -> Result<(), Error> {
    if minimum(weights, capacity)? > device.max_working_set() {
        return Err(Error::FlashNextMemoryShortfall);
    }
    Ok(())
}

/// A validated family ceiling always stays inside physical RAM and the GPU
/// recommendation.
///
/// Upstream: `load_memory.zig:69  pub fn ceiling`.
///
/// # Errors
/// [`Error::NoMemoryReading`] without a usable reading, [`Error::BadLoadLimit`]
/// for a bad override.
pub fn ceiling(ram: Option<u64>, working: u64, text: Option<&str>) -> Result<u64, Error> {
    let total = ram.ok_or(Error::NoMemoryReading)?;
    if total == 0 || working == 0 {
        return Err(Error::NoMemoryReading);
    }
    let top = total.min(working);
    let value = text.unwrap_or("").trim_matches(|c| c == ' ' || c == '\t');
    if value.is_empty() {
        return Ok(top.min(total / 100 * 70));
    }
    let gb = value.parse::<f64>().map_err(|_| Error::BadLoadLimit)?;
    if !gb.is_finite() || gb <= 0.0 {
        return Err(Error::BadLoadLimit);
    }
    let bytes = gb * 1e9;
    if bytes >= top as f64 {
        return Ok(top);
    }
    Ok(bytes as u64)
}

/// Upstream: `load_memory.zig:83  pub fn admitUnder`.
///
/// # Errors
/// As [`ceiling`], [`minimum`] and [`Error::FlashNextMemoryShortfall`].
pub fn admit_under<D: WorkingSet>(
    device: &D,
    weights: u64,
    capacity: usize,
    ram: Option<u64>,
    text: Option<&str>,
    extra: u64,
) -> Result<u64, Error> {
    let cap = ceiling(ram, device.max_working_set(), text)?;
    if add(minimum(weights, capacity)?, extra)? > cap {
        return Err(Error::FlashNextMemoryShortfall);
    }
    Ok(cap)
}

/// Upstream: `load_memory.zig:90  pub const Budget`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Budget {
    pub steady: u64,
    pub building: u64,
}

impl Budget {
    /// Upstream: `load_memory.zig:93  pub fn peak`.
    pub fn peak(&self) -> u64 {
        self.for_phase(true)
    }

    /// Upstream: `load_memory.zig:96  pub fn forPhase`.
    pub fn for_phase(&self, needs_build: bool) -> u64 {
        if needs_build {
            self.steady.max(self.building)
        } else {
            self.steady
        }
    }
}

/// The pack phase precedes weight loading; charge its overlap, not a sum of
/// disjoint phase peaks.
///
/// Upstream: `load_memory.zig:102  pub fn budget`.
///
/// # Errors
/// [`Error::Overflow`] on a past-`u64` charge.
pub fn budget(
    weights: u64,
    capacity: usize,
    inventory: Inventory,
    extra: u64,
) -> Result<Budget, Error> {
    budget_live(weights, capacity, inventory, extra, 0)
}

/// Upstream: `load_memory.zig:106  pub fn budgetForShape`.
///
/// # Errors
/// [`Error::Overflow`] on a past-`u64` charge.
pub fn budget_for_shape(
    s: Shape,
    has_mtp: bool,
    weights: u64,
    capacity: usize,
    inventory: Inventory,
    extra: u64,
) -> Result<Budget, Error> {
    budget_live_for_shape(s, has_mtp, weights, capacity, inventory, extra, 0, true)
}

/// Upstream: `load_memory.zig:110  pub fn budgetLive`.
///
/// # Errors
/// [`Error::Overflow`] on a past-`u64` charge.
pub fn budget_live(
    source_files: u64,
    capacity: usize,
    inventory: Inventory,
    extra: u64,
    existing: u64,
) -> Result<Budget, Error> {
    budget_live_for(source_files, capacity, inventory, extra, existing, true)
}

/// Upstream: `load_memory.zig:114  pub fn budgetLiveFor`.
///
/// # Errors
/// [`Error::Overflow`] on a past-`u64` charge.
pub fn budget_live_for(
    source_files: u64,
    capacity: usize,
    inventory: Inventory,
    extra: u64,
    existing: u64,
    second_prompt: bool,
) -> Result<Budget, Error> {
    budget_live_for_shape(
        FLASHNEXT_125B,
        true,
        source_files,
        capacity,
        inventory,
        extra,
        existing,
        second_prompt,
    )
}

/// Upstream: `load_memory.zig:118  pub fn budgetLiveForShape`.
///
/// # Errors
/// [`Error::Overflow`] on a past-`u64` charge or [`Error::ContextTooLong`].
#[allow(clippy::too_many_arguments)]
pub fn budget_live_for_shape(
    s: Shape,
    has_mtp: bool,
    source_files: u64,
    capacity: usize,
    inventory: Inventory,
    extra: u64,
    existing: u64,
    second_prompt: bool,
) -> Result<Budget, Error> {
    let _ = source_files; // source file padding and transformed source payloads are not resident decode weights
    let fixed = add(
        plan_for_shape(s, has_mtp, inventory.raw, capacity, second_prompt)?.total()?,
        extra,
    )?;
    let resident = inventory.resident().map_err(|_| Error::Overflow)?;
    let building_inv = inventory.building().map_err(|_| Error::Overflow)?;
    Ok(Budget {
        steady: add(fixed, resident)?,
        building: add(add(MARGIN, existing)?, building_inv)?,
    })
}

/// Upstream: `load_memory.zig:130  pub fn admitInventory`.
///
/// # Errors
/// As [`ceiling`], [`budget`] and [`Error::FlashNextMemoryShortfall`].
pub fn admit_inventory<D: WorkingSet>(
    device: &D,
    weights: u64,
    capacity: usize,
    ram: Option<u64>,
    text: Option<&str>,
    extra: u64,
    inventory: Inventory,
) -> Result<u64, Error> {
    let cap = ceiling(ram, device.max_working_set(), text)?;
    if budget(weights, capacity, inventory, extra)?.peak() > cap {
        return Err(Error::FlashNextMemoryShortfall);
    }
    Ok(cap)
}

/// Upstream: `load_memory.zig:136  pub fn admitPhase`.
///
/// # Errors
/// As [`ceiling`], [`budget_live`] and [`admit_budget`].
#[allow(clippy::too_many_arguments)]
pub fn admit_phase<D: WorkingSet>(
    device: &D,
    weights: u64,
    capacity: usize,
    ram: Option<u64>,
    text: Option<&str>,
    extra: u64,
    inventory: Inventory,
    existing: u64,
    needs_build: bool,
) -> Result<u64, Error> {
    let cap = ceiling(ram, device.max_working_set(), text)?;
    admit_budget(cap, budget_live(weights, capacity, inventory, extra, existing)?, needs_build)
}

/// Upstream: `load_memory.zig:141  pub fn admitBudget`.
///
/// # Errors
/// [`Error::FlashNextMemoryShortfall`] when the phase does not fit.
pub fn admit_budget(cap: u64, value: Budget, needs_build: bool) -> Result<u64, Error> {
    if value.for_phase(needs_build) > cap {
        return Err(Error::FlashNextMemoryShortfall);
    }
    Ok(cap)
}

/// The settings a cache budget charges.
pub trait CacheSettings: Clone {
    fn startup_extra(&self) -> u64;
    fn with_startup_extra(&self, bytes: u64) -> Self;
}

impl CacheSettings for crate::window_config::Settings {
    fn startup_extra(&self) -> u64 {
        self.startup_extra
    }
    fn with_startup_extra(&self, bytes: u64) -> Self {
        let mut out = *self;
        out.startup_extra = bytes;
        out
    }
}

/// An explicit cache is real storage even when the later cache policy allows
/// it past its ordinary budget.
///
/// Upstream: `load_memory.zig:149  pub fn withCache`.
///
/// # Errors
/// [`Error::BadCacheBudget`] for a bad cache size, [`Error::Overflow`] past
/// `u64`.
pub fn with_cache<S: CacheSettings>(settings: S, gib: Option<f64>) -> Result<S, Error> {
    let Some(n) = gib else {
        return Ok(settings);
    };
    if !n.is_finite() || n < 0.0 || n >= 17_179_869_184.0 {
        return Err(Error::BadCacheBudget);
    }
    let extra = (n * GIB as f64) as u64;
    let total = add(settings.startup_extra(), extra)?;
    Ok(settings.with_startup_extra(total))
}

/// Upstream: `load_memory.zig:160  pub fn growingFits`.
pub fn growing_fits(held: u64, added: u64, cap: u64) -> bool {
    if held > cap || added > cap - held {
        return false;
    }
    MARGIN <= cap - held - added
}

/// Indexed shards counted once, including subfolders; metadata/stat only, no
/// weight payload or packed cache read.
///
/// Upstream: `load_memory.zig:164  pub fn weightBytes`.
///
/// # Errors
/// [`Error::Io`] when the shard list or metadata cannot be read,
/// [`Error::Overflow`] past `u64`.
pub fn weight_bytes(dir: &Path) -> Result<u64, Error> {
    let paths = tensorfold_core::checkpoint::shard_files(dir).map_err(|_| Error::Io)?;
    let mut total = 0u64;
    for path in &paths {
        let size = std::fs::metadata(path).map_err(|_| Error::Io)?.len();
        total = add(total, size)?;
    }
    let tfq3 = tfq3_files::scan(dir, tfq3_files::MAX_LAYERS).map_err(|_| Error::Io)?;
    if tfq3.any {
        total = add(total, tfq3.total_bytes)?;
    }
    Ok(total)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::shape::{QWEN4_35B};

    struct Device {
        cap: u64,
    }

    impl Device {
        fn cap(cap: u64) -> Device {
            Device { cap }
        }
    }

    impl WorkingSet for Device {
        fn max_working_set(&self) -> u64 {
            self.cap
        }
    }

    const TRAINED: usize = TRAINED_USIZE;
    const WINDOW_MAX: usize = 4 * crate::shape::FLASHNEXT_125B.trained + 64;

    /// Upstream: `load_memory.zig:211`.
    #[test]
    fn flash_next_memory_a_working_set_just_above_the_old_floor_refuses_before_buffers() {
        let device = Device::cap(10752 * GIB / 100);
        let weights = 10546 * GIB / 100;
        assert!(weights + MARGIN <= device.max_working_set());
        assert_eq!(
            admit(&device, weights, 262_144),
            Err(Error::FlashNextMemoryShortfall)
        );
    }

    /// Upstream: `load_memory.zig:223`.
    #[test]
    fn flash_next_memory_exact_bound_overflow_and_long_window_growth() {
        let bytes = minimum(100 * GIB, TRAINED).unwrap();
        assert_eq!(admit(&Device::cap(bytes), 100 * GIB, TRAINED), Ok(()));
        assert_eq!(
            admit(&Device::cap(bytes - 1), 100 * GIB, TRAINED),
            Err(Error::FlashNextMemoryShortfall)
        );
        assert_eq!(
            minimum(u64::MAX, TRAINED),
            Err(Error::Overflow)
        );
        assert_eq!(minimum(0, WINDOW_MAX + 4), Err(Error::ContextTooLong));
        assert!(minimum(100 * GIB, WINDOW_MAX).unwrap() > bytes);
        let p = plan(0, TRAINED).unwrap();
        assert_eq!(2 * prompt::bytes(), p.prompts);
        assert_eq!(MARGIN, p.reserve);
        assert_eq!(64, p.keepalive);
    }

    /// Upstream: `load_memory.zig:237`.
    #[test]
    fn flash_next_memory_ceiling_caps_overrides_and_unknown_readings_refuse_safely() {
        assert_eq!(ceiling(Some(100 * GIB), 90 * GIB, None), Ok(70 * GIB));
        assert_eq!(ceiling(Some(100 * GIB), 60 * GIB, None), Ok(60 * GIB));
        assert_eq!(
            ceiling(Some(100 * GIB), 90 * GIB, Some("85.5")),
            Ok(85_500_000_000)
        );
        assert_eq!(
            ceiling(Some(100 * GIB), 90 * GIB, Some("1000")),
            Ok(90 * GIB)
        );
        assert_eq!(
            ceiling(Some(100 * GIB), 120 * GIB, Some("1000")),
            Ok(100 * GIB)
        );
        for v in ["0", "-2", "nan", "inf", "no"] {
            assert_eq!(
                ceiling(Some(100 * GIB), 90 * GIB, Some(v)),
                Err(Error::BadLoadLimit),
                "{v}"
            );
        }
        assert_eq!(ceiling(None, 1, None), Err(Error::NoMemoryReading));
        assert_eq!(ceiling(Some(1), 0, None), Err(Error::NoMemoryReading));
        assert_eq!(
            ceiling(Some(u64::MAX), u64::MAX, Some("1e300")),
            Ok(u64::MAX)
        );
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        struct Settings {
            startup_extra: u64,
        }
        impl CacheSettings for Settings {
            fn startup_extra(&self) -> u64 {
                self.startup_extra
            }
            fn with_startup_extra(&self, bytes: u64) -> Self {
                Settings {
                    startup_extra: bytes,
                }
            }
        }
        let large = with_cache(
            Settings { startup_extra: 0 },
            Some(100.0),
        )
        .unwrap();
        assert_eq!(100 * GIB, large.startup_extra);
        let device = Device::cap(128 * GIB);
        assert_eq!(
            admit_under(&device, 100 * GIB, TRAINED, Some(128 * GIB), None, large.startup_extra),
            Err(Error::FlashNextMemoryShortfall)
        );
        assert_eq!(
            with_cache(Settings { startup_extra: 0 }, Some(f64::NAN)),
            Err(Error::BadCacheBudget)
        );
        assert!(growing_fits(0, 8 * GIB, 10 * GIB));
        assert!(!growing_fits(0, 8 * GIB + 1, 10 * GIB));
        assert!(!growing_fits(u64::MAX, 1, u64::MAX));
    }

    /// Upstream: `load_memory.zig:267`.
    #[test]
    fn flash_next_memory_transformed_and_pack_peaks_refuse_beyond_the_known_buffer_floor() {
        let fixed = minimum(0, TRAINED).unwrap();
        let inventory = Inventory {
            raw: 100 * GIB,
            source: GIB,
            decode: GIB,
            prompt: GIB,
            ..Default::default()
        };
        assert_eq!(
            admit_inventory(
                &Device::cap(fixed + 1),
                0,
                TRAINED,
                Some(u64::MAX),
                Some("1e300"),
                0,
                inventory
            ),
            Err(Error::FlashNextMemoryShortfall)
        );
        let b = budget(100 * GIB, TRAINED, inventory, 0).unwrap();
        assert!(b.steady > 100 * GIB + fixed);
        let convert = budget(
            0,
            TRAINED,
            Inventory {
                source: 64 * GIB,
                decode: GIB,
                prompt: GIB,
                ..Default::default()
            },
            0,
        )
        .unwrap();
        assert!(convert.building > convert.steady);
        assert_eq!(
            budget(
                0,
                TRAINED,
                Inventory {
                    decode: u64::MAX,
                    ..Default::default()
                },
                0
            ),
            Err(Error::Overflow)
        );
    }

    /// Upstream: `load_memory.zig:293`.
    #[test]
    fn flash_next_memory_validated_no_build_routes_admit_a_steady_fit_without_charging_a_skipped_conversion() {
        let inventory = Inventory {
            raw: GIB,
            source: 64 * GIB,
            decode: GIB,
            prompt: GIB,
            ..Default::default()
        };
        let p = budget_live(1000 * GIB, TRAINED, inventory, 0, 0).unwrap();
        let same = budget_live(GIB, TRAINED, inventory, 0, 0).unwrap();
        // Padding and unused source-file bytes change neither the resident
        // payload nor the build's touched source.
        assert_eq!(p, same);
        let cap = p.steady + GIB;
        assert!(p.building > cap);
        assert_eq!(
            admit_phase(
                &Device::cap(cap),
                1000 * GIB,
                TRAINED,
                Some(256 * GIB),
                Some("1e300"),
                0,
                inventory,
                0,
                false
            ),
            Ok(cap)
        );
        assert_eq!(
            admit_phase(
                &Device::cap(cap),
                GIB,
                TRAINED,
                Some(256 * GIB),
                Some("1e300"),
                0,
                inventory,
                0,
                true
            ),
            Err(Error::FlashNextMemoryShortfall)
        );
    }

    /// Upstream: `load_memory.zig:315`.
    #[test]
    fn flash_next_memory_cold_construction_has_no_future_prompt_session_or_vision_buffers_live() {
        let inventory = Inventory {
            source: GIB,
            decode: 2 * GIB,
            prompt: 3 * GIB,
            ..Default::default()
        };
        let ordinary = budget_live(10 * GIB, TRAINED, inventory, 0, 512).unwrap();
        let requested = budget_live(10 * GIB, TRAINED, inventory, 8 * GIB, 512).unwrap();
        assert_eq!(ordinary.building, requested.building);
        assert_eq!(ordinary.steady + 8 * GIB, requested.steady);
        assert_eq!(10 * GIB + 512, requested.building);
    }

    /// Upstream: `load_memory.zig:324`.
    #[test]
    fn flash_next_memory_the_unused_prompt_plane_is_omitted_at_the_same_capacity_and_build_phase() {
        let one = plan_for(0, TRAINED, false).unwrap();
        let twin = plan(0, TRAINED).unwrap();
        assert_eq!(prompt::bytes(), one.prompts);
        assert_eq!(prompt::bytes(), twin.prompts - one.prompts);
        assert_eq!(6_615_590_788, twin.total().unwrap() - one.total().unwrap());
        assert_eq!(one.attention, twin.attention);
        assert_eq!(one.states, twin.states);
        let inventory = Inventory {
            raw: GIB,
            ..Default::default()
        };
        let a = budget_live_for(0, TRAINED, inventory, 0, 0, false).unwrap();
        let b = budget_live(0, TRAINED, inventory, 0, 0).unwrap();
        assert_eq!(
            twin.total().unwrap() - one.total().unwrap(),
            b.steady - a.steady
        );
        assert_eq!(a.building, b.building);
    }

    /// Upstream: `load_memory.zig:343`.
    #[test]
    fn flash_next_memory_smaller_capacities_and_one_prompt_plane_charge_their_actual_selectors_and_scratch() {
        let small = plan_for(0, 65_568, false).unwrap();
        let twin = plan_for(0, 65_568, true).unwrap();
        let full = plan_for(0, TRAINED, true).unwrap();
        assert_eq!(prompt::bytes(), small.prompts);
        assert_eq!(prompt::bytes(), twin.prompts - small.prompts);
        assert!(small.selectors < twin.selectors && twin.selectors < full.selectors);
        assert!(small.attention < full.attention);
        let inventory = Inventory {
            raw: GIB,
            ..Default::default()
        };
        let a = budget_live_for(0, 65_568, inventory, 0, 0, false).unwrap();
        let b = budget_live_for(0, 65_568, inventory, 0, 0, true).unwrap();
        assert_eq!(
            twin.total().unwrap() - small.total().unwrap(),
            b.steady - a.steady
        );
        assert_eq!(a.building, b.building);
    }

    /// Upstream: `load_memory.zig:360`.
    #[test]
    fn flash_next_memory_125b_shape_pricing_matches_legacy_constants_byte_for_byte_and_35b_scales_down() {
        assert_eq!(4_400_765_252, prompt::bytes_for(FLASHNEXT_125B));
        assert_eq!(prompt::bytes(), prompt::bytes_for(FLASHNEXT_125B));
        assert_eq!(3_186_527_556, prompt::bytes_for(QWEN4_35B));
        assert_eq!(
            25_886_113_992,
            minimum_for_shape(FLASHNEXT_125B, true, 0, TRAINED).unwrap()
        );
        assert_eq!(
            minimum(0, TRAINED).unwrap(),
            minimum_for_shape(FLASHNEXT_125B, true, 0, TRAINED).unwrap()
        );
        assert_eq!(
            20_522_917_832,
            minimum_for_shape(QWEN4_35B, false, 0, TRAINED).unwrap()
        );
        assert_eq!(
            21_143_675_592,
            minimum_for_shape(QWEN4_35B, true, 0, TRAINED).unwrap()
        );
        assert_eq!(
            39_183_376_328,
            minimum_for_shape(QWEN4_35B, false, 0, QWEN4_35B.trained).unwrap()
        );
        assert_eq!(
            minimum_for_shape(QWEN4_35B, false, 0, QWEN4_35B.max_context() + 4),
            Err(Error::ContextTooLong)
        );
    }
}
