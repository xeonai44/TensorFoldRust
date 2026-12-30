//! Read-only Metal admission: the loader's placement counters and the
//! whole-path plan, with no weight uploads or kernels.
//!
//! Port of the host surface of `zig/src/families/qwen4/metal_plan.zig`
//! (119 lines): `Inventory` (`at`), `Options`, `Fit`, `inventory`, `room`,
//! `cacheBytes`, `fit`, `hint` and `fitHint`. The engine comparison and the
//! device `Storage` ride the unported Metal host/engine stack.

use std::path::Path;

use crate::config::Config;
use crate::device_weights::{self, PlaceBackend, PlaceError};
use crate::fields::{Problem, UnsupportedQwen4};
use crate::input_embedding::{self, Bytes, EmbeddingBackend, Residency};
use crate::metal_draw::{self, Qwen4DrawShape};
use crate::metal_tfq6;
use crate::metal_tfq6_layout::{self, MetalTfq6LayoutError};
use crate::moe_quant::{self, MoeError};
use crate::native_admission::{self, AdmissionError, Backend, Plan};
use crate::reader::{NoRelease, Reader, ReaderError};
use crate::serve_context;
use crate::weights::SharedExpert;

/// The planning refusals (upstream's inferred error set).
#[derive(Debug)]
pub enum PlanError {
    /// `error.UnsupportedQwen4`.
    Unsupported,
    Admission(AdmissionError),
    /// `error.Qwen4PathDoesNotFit`.
    Qwen4PathDoesNotFit,
    /// `error.Qwen4MemoryBudget`.
    Qwen4MemoryBudget,
    /// `error.BadCacheBudget`.
    BadCacheBudget,
    Draw(Qwen4DrawShape),
    Moe(MoeError),
    Tfq6(MetalTfq6LayoutError),
    Reader(ReaderError),
    Place(PlaceError),
    /// `error.Overflow` from an `i.at(rows)` addition.
    Overflow,
}

impl PlanError {
    fn is_path_does_not_fit(&self) -> bool {
        matches!(self, PlanError::Qwen4PathDoesNotFit)
    }
}

impl std::fmt::Display for PlanError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            PlanError::Unsupported => f.write_str("UnsupportedQwen4"),
            PlanError::Admission(e) => write!(f, "{e}"),
            PlanError::Qwen4PathDoesNotFit => f.write_str("Qwen4PathDoesNotFit"),
            PlanError::Qwen4MemoryBudget => f.write_str("Qwen4MemoryBudget"),
            PlanError::BadCacheBudget => f.write_str("BadCacheBudget"),
            PlanError::Draw(e) => write!(f, "{e}"),
            PlanError::Moe(e) => write!(f, "{e}"),
            PlanError::Tfq6(e) => write!(f, "{e}"),
            PlanError::Reader(e) => write!(f, "{e}"),
            PlanError::Place(e) => write!(f, "{e}"),
            PlanError::Overflow => f.write_str("Overflow"),
        }
    }
}

impl std::error::Error for PlanError {}

impl From<UnsupportedQwen4> for PlanError {
    fn from(_: UnsupportedQwen4) -> Self {
        PlanError::Unsupported
    }
}

impl From<AdmissionError> for PlanError {
    fn from(e: AdmissionError) -> Self {
        match e {
            AdmissionError::Qwen4PathDoesNotFit => PlanError::Qwen4PathDoesNotFit,
            other => PlanError::Admission(other),
        }
    }
}

impl From<Qwen4DrawShape> for PlanError {
    fn from(e: Qwen4DrawShape) -> Self {
        PlanError::Draw(e)
    }
}

impl From<MoeError> for PlanError {
    fn from(e: MoeError) -> Self {
        PlanError::Moe(e)
    }
}

impl From<MetalTfq6LayoutError> for PlanError {
    fn from(e: MetalTfq6LayoutError) -> Self {
        PlanError::Tfq6(e)
    }
}

impl From<ReaderError> for PlanError {
    fn from(e: ReaderError) -> Self {
        PlanError::Reader(e)
    }
}

impl From<PlaceError> for PlanError {
    fn from(e: PlaceError) -> Self {
        PlanError::Place(e)
    }
}

/// The Metal plan's storage sink during the dry inventory walk: it counts
/// allocations and never uploads (upstream `metal_plan.zig:6 Storage`).
struct PlanStorage;

impl EmbeddingBackend for PlanStorage {
    type Buffer = ();
    type Mapped = ();

    fn allocation_bytes(n: usize) -> u64 {
        n as u64
    }

    fn upload(&mut self, _bytes: &[u8]) -> Result<Self::Buffer, ReaderError> {
        // The dry walk never reaches upload (upstream error.PlanWouldUpload).
        Err(ReaderError::Unsupported)
    }

    fn release(&mut self, _buffer: Self::Buffer) {
        unreachable!("the dry walk never allocates a buffer");
    }
}

impl PlaceBackend for PlanStorage {
    fn drain(&mut self) -> Result<(), crate::node_trace::Fail> {
        Ok(())
    }
}

/// The loader's placement counters (upstream `metal_plan.zig:15
/// Inventory`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Inventory {
    pub weights: u64,
    pub embedding: Bytes,
    pub tfp6: bool,
}

impl Inventory {
    /// The weights plus the TFP6 routed scratch for `rows` (upstream
    /// `metal_plan.zig:20 at`).
    pub fn at(&self, rows: usize) -> Result<u64, PlanError> {
        let extra = if self.tfp6 {
            metal_tfq6::scratch_bytes(rows) as u64
        } else {
            0
        };
        self.weights.checked_add(extra).ok_or(PlanError::Overflow)
    }
}

/// The plan's knobs (upstream `metal_plan.zig:25 Options`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Options {
    pub context: Option<i64>,
    pub lanes: u32,
    pub lanes_fixed: bool,
    pub prompt_cache_gib: Option<f64>,
}

impl Default for Options {
    fn default() -> Options {
        Options {
            context: None,
            lanes: 8,
            lanes_fixed: false,
            prompt_cache_gib: None,
        }
    }
}

/// The fitted host plan (upstream `metal_plan.zig:31 Fit`).
#[derive(Clone, Debug, PartialEq)]
pub struct Fit {
    pub plan: Plan,
    pub context: usize,
    pub streams: usize,
    pub cache: u64,
    pub draw: u64,
}

/// Measure the checkpoint's weights, MoE files and input table without
/// uploading anything (upstream `metal_plan.zig:34 inventory`).
///
/// Labelled adaptation: upstream's `Reader.openLayout` consults
/// `exlr8_release.zig`; the crate's reader seam is [`NoRelease`], so an
/// EXLR8 release folder is unported and refused by the ordinary reader.
pub fn inventory(dir: &Path, c: &Config, p: &mut Problem) -> Result<Inventory, PlanError> {
    native_admission::check(c, Backend::Metal, p)?;
    let uses_tfp6 = c.experts > 0 && metal_tfq6::has_first(dir);
    let experts = if uses_tfp6 {
        metal_tfq6_layout::bytes(dir, c, p)?
    } else {
        moe_quant::bytes(dir, c, p)?
    };
    let shared = if uses_tfp6 {
        SharedExpert::Tfp6
    } else {
        SharedExpert::Safetensors
    };
    let reader = Reader::open_layout::<NoRelease>(dir, c, shared, p)?;
    let weights = device_weights::Placed::<PlanStorage>::measure(&reader, c, p)?;
    let embedding = input_embedding::measure::<PlanStorage>(&reader, c, Residency::Auto, p)?;
    let weights = weights
        .checked_add(experts as u64)
        .ok_or(PlanError::Overflow)?;
    Ok(Inventory {
        weights,
        embedding,
        tfp6: uses_tfp6,
    })
}

/// The budget left after allocations and reserve (upstream
/// `metal_plan.zig:50 room`).
pub fn room(working_set: u64, allocated: u64, reserve: u64) -> Result<u64, PlanError> {
    if working_set == 0 {
        return Err(PlanError::Qwen4MemoryBudget);
    }
    Ok(working_set
        .saturating_sub(allocated)
        .saturating_sub(reserve))
}

/// The prompt cache bytes: an explicit GiB budget, else a tenth of the
/// room capped at 8 GiB (upstream `metal_plan.zig:54 cacheBytes`).
pub fn cache_bytes(room_bytes: u64, asked: Option<f64>) -> Result<u64, PlanError> {
    if let Some(g) = asked {
        if !g.is_finite() || g < 0.0 || g >= 17_179_869_184.0 {
            return Err(PlanError::BadCacheBudget);
        }
        return Ok((g * 1_073_741_824.0) as u64);
    }
    Ok((8u64 << 30).min(room_bytes / 10))
}

/// Fit the whole path at the requested context and lanes (upstream
/// `metal_plan.zig:62 fit`).
pub fn fit(
    c: &Config,
    i: Inventory,
    o: Options,
    available: u64,
    p: &mut Problem,
) -> Result<Fit, PlanError> {
    let capacity = serve_context::choose(o.context, c.context, c.context, p)?;
    if o.lanes == 0 || o.lanes > 128 {
        return Err(p.reject("--parallel").into());
    }
    let cache = cache_bytes(available, o.prompt_cache_gib)?;
    if cache > available {
        return Err(PlanError::Qwen4PathDoesNotFit);
    }
    let mut streams = o.lanes as usize;
    while streams > 0 {
        let rows = 128.min(streams * 16);
        let draw = metal_draw::draw_bytes(c.vocab, rows, streams)? as u64;
        if draw > available - cache {
            if o.lanes_fixed {
                return Err(PlanError::Qwen4PathDoesNotFit);
            }
            streams -= 1;
            continue;
        }
        let options = native_admission::Options {
            capacity,
            window: 16,
            streams,
            budget: available - cache - draw,
            embedding: i.embedding,
            ..Default::default()
        };
        match native_admission::Plan::make(c, Backend::Metal, i.at(rows)?, &options, p) {
            Ok(plan) => {
                return Ok(Fit {
                    plan,
                    context: capacity,
                    streams,
                    cache,
                    draw,
                });
            }
            Err(AdmissionError::Qwen4PathDoesNotFit) if !o.lanes_fixed => {
                streams -= 1;
                continue;
            }
            Err(err) => return Err(err.into()),
        }
    }
    Err(PlanError::Qwen4PathDoesNotFit)
}

/// The largest cache budget or token window the unchanged admission
/// accepts as one flag changes (upstream `metal_plan.zig:87 hint`).
pub fn hint(c: &Config, i: Inventory, o: Options, available: u64) -> Result<String, PlanError> {
    let mut p = Problem::new();
    match fit(c, i, o, available, &mut p) {
        Ok(_) => return Ok(String::new()),
        Err(err) if !err.is_path_does_not_fit() => return Ok(String::new()),
        Err(_) => {}
    }
    let capacity = serve_context::choose(o.context, c.context, c.context, &mut p)?;
    let mut off = o;
    off.prompt_cache_gib = Some(0.0);
    if !o.lanes_fixed {
        off.lanes = 1;
    }
    let mut out = String::new();
    match fit(c, i, off, available, &mut p) {
        Ok(f) => {
            let maximum = available - f.plan.device - f.draw;
            out.push_str(&format!(
                "; use --prompt-cache-gib {:.30} or less at --context {capacity}",
                maximum as f64 / 1_073_741_824.0
            ));
        }
        Err(err) if !err.is_path_does_not_fit() => return Ok(String::new()),
        Err(_) => {}
    }
    let mut low: usize = 0;
    let mut high = capacity.min(c.context);
    while low < high {
        let mid = low + (high - low).div_ceil(2);
        let mut smaller = o;
        smaller.context = Some(mid as i64);
        match fit(c, i, smaller, available, &mut p) {
            Ok(_) => low = mid,
            Err(err) if !err.is_path_does_not_fit() => return Ok(String::new()),
            Err(_) => high = mid - 1,
        }
    }
    if low > 0 && low < capacity {
        out.push_str(&format!(
            "; use --context {low} or less with the current prompt cache"
        ));
    }
    Ok(out)
}

/// The options `fitHint` reads (upstream's `anytype o` fields).
pub struct FitHintOptions<'a> {
    pub dir: &'a Path,
    pub context: Option<i64>,
    pub lanes: u32,
    pub lanes_fixed: bool,
    pub prompt_cache_gib: Option<f64>,
}

/// Best-effort diagnostics: an unreadable inventory never replaces the
/// original admission error (upstream `metal_plan.zig:111 fitHint`).
pub fn fit_hint(o: &FitHintOptions<'_>, c: &Config, available: u64, problem: &mut Problem) {
    let mut ignored = Problem::new();
    let Ok(i) = inventory(o.dir, c, &mut ignored) else {
        return;
    };
    let options = Options {
        context: o.context,
        lanes: o.lanes,
        lanes_fixed: o.lanes_fixed,
        prompt_cache_gib: o.prompt_cache_gib,
    };
    let Ok(text) = hint(c, i, options, available) else {
        return;
    };
    problem.set_fit_hint(&text);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Kind;

    fn native() -> Config {
        let mut p = Problem::new();
        crate::config::parse(
            include_bytes!("../tests/fixtures/native-dense.json"),
            &mut p,
        )
        .expect("the fixture admits")
    }

    /// Mirrors `metal_plan_test.zig:92` "plan: Compact-sized 24 GiB refusal
    /// names the largest fitting cache and context".
    #[test]
    fn compact_sized_24_gib_refusal_names_the_largest_fitting_cache_and_context() {
        let mut p = Problem::new();
        let mut c = native();
        c.context = 1 << 20;
        c.layers = 40;
        c.hidden = 2048;
        c.vocab = 248320;
        c.intermediate = 512;
        c.streams = 4;
        c.lowrank = 256;
        c.heads = 16;
        c.kv_heads = 2;
        c.head_dim = 256;
        c.index_heads = 4;
        c.index_budget = 512;
        c.index_ratio = 4;
        c.key_heads = 16;
        c.value_heads = 32;
        c.ple_dim = 2048;
        c.experts = 256;
        c.top_k = 8;
        for layer in 0..c.layers {
            c.kinds[layer] = if layer % 4 == 3 {
                Kind::IndexedAttention
            } else {
                Kind::LinearAttention
            };
        }
        let gib: u64 = 1 << 30;
        let available: u64 = 14 * gib;
        let options = Options {
            context: Some(32768),
            lanes: 1,
            lanes_fixed: true,
            prompt_cache_gib: Some(0.0),
        };
        let empty = fit(
            &c,
            Inventory {
                weights: 0,
                ..Default::default()
            },
            options,
            available,
            &mut p,
        )
        .expect("the empty inventory fits");
        let inventory = Inventory {
            weights: available - empty.plan.device - empty.draw,
            ..Default::default()
        };
        let mut refused = options;
        refused.context = Some(4096);
        refused.prompt_cache_gib = None;
        assert!(matches!(
            fit(&c, inventory, refused, available, &mut p),
            Err(PlanError::Qwen4PathDoesNotFit)
        ));
        let text = hint(&c, inventory, refused, available).expect("hint builds");
        let marker = "--prompt-cache-gib ";
        let start = text.find(marker).expect("cache hint") + marker.len();
        let end = text[start..]
            .find(' ')
            .map(|i| start + i)
            .expect("cache value ends at a space");
        let maximum: f64 = text[start..end].parse().expect("cache value parses");
        let mut smaller = refused;
        smaller.prompt_cache_gib = Some(maximum);
        assert!(fit(&c, inventory, smaller, available, &mut p).is_ok());
        smaller.prompt_cache_gib = Some(maximum + 1.0 / 1_073_741_824.0);
        assert!(matches!(
            fit(&c, inventory, smaller, available, &mut p),
            Err(PlanError::Qwen4PathDoesNotFit)
        ));
        let mut long = options;
        long.context = Some(49152);
        let context_hint = hint(&c, inventory, long, available).expect("context hint builds");
        assert!(context_hint.contains("--context 32768 or less"));
        assert!(fit(&c, inventory, options, available, &mut p).is_ok());
        let mut next = options;
        next.context = Some(32769);
        assert!(matches!(
            fit(&c, inventory, next, available, &mut p),
            Err(PlanError::Qwen4PathDoesNotFit)
        ));
        let impossible = Inventory {
            weights: 24 * gib,
            ..Default::default()
        };
        assert_eq!(
            hint(&c, impossible, refused, available).expect("impossible hint stays empty"),
            ""
        );
    }

    #[test]
    fn room_and_cache_bytes_clamp_and_refuse_invalid_budgets() {
        assert!(matches!(room(0, 0, 0), Err(PlanError::Qwen4MemoryBudget)));
        assert_eq!(room(64, 10, 4).ok(), Some(50));
        assert_eq!(room(64, 100, 4).ok(), Some(0));
        assert_eq!(room(64, 10, 100).ok(), Some(0));
        assert_eq!(cache_bytes(10 << 30, None).ok(), Some(1 << 30));
        assert_eq!(cache_bytes(100 << 30, None).ok(), Some(8 << 30));
        assert_eq!(cache_bytes(0, Some(0.5)).ok(), Some(1 << 29));
        assert_eq!(cache_bytes(0, Some(0.0)).ok(), Some(0));
        assert!(matches!(
            cache_bytes(0, Some(-0.1)),
            Err(PlanError::BadCacheBudget)
        ));
        assert!(matches!(
            cache_bytes(0, Some(f64::NAN)),
            Err(PlanError::BadCacheBudget)
        ));
        assert!(matches!(
            cache_bytes(0, Some(f64::INFINITY)),
            Err(PlanError::BadCacheBudget)
        ));
        assert!(matches!(
            cache_bytes(0, Some(17_179_869_184.0)),
            Err(PlanError::BadCacheBudget)
        ));
        assert!(cache_bytes(0, Some(17_179_869_184.0 - 1.0)).is_ok());
    }

    #[test]
    fn inventory_at_adds_tfp6_scratch_and_checks_overflow() {
        let plain = Inventory {
            weights: 100,
            embedding: Bytes::default(),
            tfp6: false,
        };
        assert_eq!(plain.at(16).ok(), Some(100));
        let tfp6 = Inventory {
            tfp6: true,
            ..plain
        };
        assert_eq!(
            tfp6.at(16).ok(),
            Some(100 + metal_tfq6::scratch_bytes(16) as u64)
        );
        assert_eq!(
            tfp6.at(17).ok(),
            Some(100 + metal_tfq6::scratch_bytes(17) as u64)
        );
        let max = Inventory {
            weights: u64::MAX,
            tfp6: true,
            ..plain
        };
        assert!(matches!(max.at(1), Err(PlanError::Overflow)));
        assert_eq!(
            Inventory {
                weights: u64::MAX,
                tfp6: false,
                ..plain
            }
            .at(1)
            .ok(),
            Some(u64::MAX)
        );
    }

    #[test]
    fn fit_refuses_bad_lanes_and_cache_before_planning() {
        let mut p = Problem::new();
        let c = native();
        let inventory = Inventory::default();
        let bad_lanes = Options {
            context: Some(1),
            lanes: 0,
            lanes_fixed: true,
            prompt_cache_gib: Some(0.0),
        };
        assert!(matches!(
            fit(&c, inventory, bad_lanes, 1 << 30, &mut p),
            Err(PlanError::Unsupported)
        ));
        assert_eq!(p.name(), "--parallel");
        let mut p = Problem::new();
        let too_many = Options {
            lanes: 129,
            ..bad_lanes
        };
        assert!(matches!(
            fit(&c, inventory, too_many, 1 << 30, &mut p),
            Err(PlanError::Unsupported)
        ));
        assert_eq!(p.name(), "--parallel");
        let mut p = Problem::new();
        let cache_over = Options {
            context: Some(1),
            lanes: 1,
            lanes_fixed: true,
            prompt_cache_gib: Some(100.0),
        };
        assert!(matches!(
            fit(&c, inventory, cache_over, 1 << 30, &mut p),
            Err(PlanError::Qwen4PathDoesNotFit)
        ));
    }

    #[test]
    fn fit_hint_leaves_the_problem_untouched_when_inventory_fails() {
        let c = native();
        let mut p = Problem::new();
        p.set_fit_hint("prior");
        let missing = std::env::temp_dir().join(format!(
            "tensorfold-qwen4-no-such-plan-{}",
            std::process::id()
        ));
        fit_hint(
            &FitHintOptions {
                dir: &missing,
                context: Some(1),
                lanes: 1,
                lanes_fixed: true,
                prompt_cache_gib: Some(0.0),
            },
            &c,
            1 << 30,
            &mut p,
        );
        assert_eq!(p.fit_hint(), "prior");
    }
}
