//! Metal capacity fitting prefers room for a lexical working set and
//! preserves explicit settings.
//!
//! Port of `zig/src/families/qwen4/mapped_admission.zig` (151 lines): the
//! physical memory picture, the request, the reserve/room arithmetic, and
//! the selection walks that fit a plan into the room (shrinking the streams,
//! the prompt cache, or the capacity, in that order, and preserving every
//! plan the GPU-only path can already serve).

use crate::metal_draw::draw_bytes;
use crate::metal_tfq6::scratch_bytes;
use crate::native_admission::{self as admission, AdmissionError, Backend, Plan};

/// The machine's memory picture (upstream mapped_admission.zig:7
/// Physical).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Physical {
    pub ram: u64,
    pub allocated: u64,
    pub margin: u64,
}

impl Physical {
    /// The fields with upstream's defaults (margin 2 GiB).
    pub fn new(ram: u64) -> Physical {
        Physical {
            ram,
            allocated: 0,
            margin: 2 << 30,
        }
    }
}

/// A mapped-tables request (upstream mapped_admission.zig:8 Request).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Request {
    pub physical: Physical,
    pub room: u64,
    pub cache: u64,
    pub parallel_fixed: bool,
    pub context_fixed: bool,
    pub cache_fixed: bool,
}

/// The settings a selection settles on (upstream mapped_admission.zig:23
/// Values).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Values {
    pub streams: usize,
    pub capacity: usize,
    pub cache: u64,
}

/// The lexical working set a mapped table deserves: two thirds of its
/// bytes, at least 8 GiB, never more than it has (upstream
/// mapped_admission.zig:55 reserve).
pub fn reserve(mapped: u64) -> u64 {
    // Reserve 2/3 for hashed lookups; the floor matches retention's 8 GiB
    // ceiling, capped at actual bytes.
    mapped.min((8u64 << 30).max(mapped - mapped / 3))
}

/// The room a request really has: its own, capped by RAM minus what is
/// allocated, the margin, and the reservation (upstream
/// mapped_admission.zig:60 room).
pub fn room(r: Request, mapped: u64) -> u64 {
    if mapped == 0 || r.physical.ram == 0 {
        return r.room;
    }
    r.room.min(
        r.physical
            .ram
            .saturating_sub(r.physical.allocated)
            .saturating_sub(r.physical.margin)
            .saturating_sub(reserve(mapped)),
    )
}

/// The weights a plan holds, with the TFP6 scratch when the pack is one
/// (upstream mapped_admission.zig:16 Weights).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Weights {
    pub fixed: u64,
    pub tfp6: bool,
}

impl Weights {
    pub fn at_rows(&self, rows: usize) -> u64 {
        self.fixed
            + if self.tfp6 {
                scratch_bytes(rows) as u64
            } else {
                0
            }
    }
}

/// One admitted selection: the options, the plan, the cache and room, and
/// what the mapping reduced (upstream mapped_admission.zig:24 Selection).
#[derive(Clone, Debug, PartialEq)]
pub struct Selection {
    pub options: admission::Options<'static>,
    pub plan: Plan,
    pub cache: u64,
    pub reserve: u64,
    pub mapped: u64,
    pub room: u64,
    pub original_room: u64,
    pub before: Option<Values>,
    pub reduced: bool,
    pub reserve_unmet: bool,
}

impl Selection {
    pub fn values(&self) -> Values {
        Values {
            streams: self.options.streams,
            capacity: self.options.capacity,
            cache: self.cache,
        }
    }

    /// The one-line description of what the mapping did (upstream
    /// mapped_admission.zig:38 describe).
    pub fn describe(&self) -> String {
        let before = self.before.unwrap_or_else(|| self.values());
        let gib = |n: u64| n as f64 / (1u64 << 30) as f64;
        if self.reserve_unmet {
            return format!(
                "Qwen4 mapped tables cannot stay in RAM at this size: need {:.2} GiB for {:.2} GiB mapped; keeping parallel {}, context {}, prompt cache {:.2} GiB; prefill may read from disk; lower --parallel, --context or --prompt-cache-gib, or use a smaller pack",
                gib(self.reserve),
                gib(self.mapped),
                self.options.streams,
                self.options.capacity,
                gib(self.cache),
            );
        }
        format!(
            "Qwen4 mapped tables: reserve {:.2} GiB of {:.2} GiB; Metal budget {:.2}->{:.2} GiB, parallel {}->{}, context {}->{}, prompt cache {:.2}->{:.2} GiB",
            gib(self.reserve),
            gib(self.mapped),
            gib(self.original_room),
            gib(self.room),
            before.streams,
            self.options.streams,
            before.capacity,
            self.options.capacity,
            gib(before.cache),
            gib(self.cache),
        )
    }
}

/// One plan attempt at a stream/context/cache setting (upstream
/// mapped_admission.zig:65 attempt).
#[allow(clippy::too_many_arguments)] // upstream's own signature
fn attempt(
    c: &crate::config::Config,
    backend: Backend,
    weights: Weights,
    base: &admission::Options<'static>,
    streams: usize,
    capacity: usize,
    cache: u64,
    limit: u64,
    p: &mut crate::fields::Problem,
) -> Result<Option<Selection>, AdmissionError> {
    let mut o = base.clone();
    o.streams = streams;
    o.capacity = capacity;
    o.mapped = None;
    let rows = admission::max_batch_rows(&o)?;
    let draw = draw_bytes(c.vocab, rows, streams)
        .map_err(|_| AdmissionError::Qwen4PathDoesNotFit)? as u64;
    if cache > limit || draw > limit - cache {
        return Ok(None);
    }
    o.budget = limit - cache - draw;
    let plan = match Plan::make(c, backend, weights.at_rows(rows), &o, p) {
        Ok(plan) => plan,
        Err(AdmissionError::Qwen4PathDoesNotFit) => return Ok(None),
        Err(e) => return Err(e),
    };
    Ok(Some(Selection {
        options: o,
        plan,
        cache,
        reserve: 0,
        mapped: 0,
        room: limit,
        original_room: limit,
        before: None,
        reduced: false,
        reserve_unmet: false,
    }))
}

/// The GPU-only walk: the streams from the requested count down to one
/// (upstream mapped_admission.zig:80 legacy).
pub fn legacy(
    c: &crate::config::Config,
    weights: Weights,
    o: &admission::Options<'static>,
    r: Request,
    p: &mut crate::fields::Problem,
) -> Result<Selection, AdmissionError> {
    let mut streams = o.streams;
    loop {
        if streams == 0 {
            break;
        }
        if let Some(s) = attempt(c, Backend::Metal, weights, o, streams, o.capacity, r.cache, r.room, p)? {
            return Ok(s);
        }
        if r.parallel_fixed {
            break;
        }
        streams -= 1;
    }
    Err(AdmissionError::Qwen4PathDoesNotFit)
}

/// The largest capacity that fits at these streams, by bisection
/// (upstream mapped_admission.zig:89 fitCapacity).
fn fit_capacity(
    c: &crate::config::Config,
    weights: Weights,
    o: &admission::Options<'static>,
    streams: usize,
    cache: u64,
    limit: u64,
    p: &mut crate::fields::Problem,
) -> Result<Option<Selection>, AdmissionError> {
    let least = o.window.min(o.capacity);
    let Some(mut best) = attempt(c, Backend::Metal, weights, o, streams, least, cache, limit, p)? else {
        return Ok(None);
    };
    let mut low = least;
    let mut high = o.capacity;
    while low < high {
        let mid = low + (high - low) / 2 + 1;
        if let Some(s) = attempt(c, Backend::Metal, weights, o, streams, mid, cache, limit, p)? {
            best = s;
            low = mid;
        } else {
            high = mid - 1;
        }
    }
    Ok(Some(best))
}

/// Fit a plan into the mapped room, preserving every plan the GPU-only path
/// can already serve (upstream mapped_admission.zig:106 select).
#[allow(clippy::too_many_arguments)] // upstream's own signature
pub fn select(
    c: &crate::config::Config,
    backend: Backend,
    weights: Weights,
    o: &admission::Options<'static>,
    r: Request,
    mapped: u64,
    p: &mut crate::fields::Problem,
) -> Result<Selection, AdmissionError> {
    if backend != Backend::Metal {
        let rows = admission::max_batch_rows(o)?;
        return Ok(Selection {
            options: o.clone(),
            plan: Plan::make(c, backend, weights.at_rows(rows), o, p)?,
            cache: r.cache,
            reserve: 0,
            mapped: 0,
            room: r.room,
            original_room: r.room,
            before: None,
            reduced: false,
            reserve_unmet: false,
        });
    }
    let limit = room(r, mapped);
    if limit == r.room {
        return legacy(c, weights, o, r, p);
    }
    let before: Option<Selection> = match legacy(c, weights, o, r, p) {
        Ok(s) => Some(s),
        Err(AdmissionError::Qwen4PathDoesNotFit) => None,
        Err(e) => return Err(e),
    };
    let mut chosen: Option<Selection> = None;
    let mut streams = o.streams;
    loop {
        if streams == 0 {
            break;
        }
        chosen = attempt(c, Backend::Metal, weights, o, streams, o.capacity, r.cache, limit, p)?;
        if chosen.is_some() || r.parallel_fixed {
            break;
        }
        streams -= 1;
    }
    let least_streams = if r.parallel_fixed { o.streams } else { 1 };
    if chosen.is_none() && !r.cache_fixed {
        if let Some(zero) = attempt(c, Backend::Metal, weights, o, least_streams, o.capacity, 0, limit, p)? {
            let mut s = zero;
            let draw = draw_bytes(c.vocab, s.plan.rows, least_streams)
                .map_err(|_| AdmissionError::Qwen4PathDoesNotFit)? as u64;
            s.cache = r.cache.min(limit - s.plan.device - draw);
            s.options.budget -= s.cache;
            chosen = Some(s);
        }
    }
    if chosen.is_none() && !r.context_fixed {
        chosen = fit_capacity(
            c,
            weights,
            o,
            least_streams,
            if r.cache_fixed { r.cache } else { 0 },
            limit,
            p,
        )?;
    }
    let Some(mut s) = chosen else {
        // The mapped allowance is advisory: preserve every plan the
        // GPU-only path can already serve.
        let mut s = before.ok_or(AdmissionError::Qwen4PathDoesNotFit)?;
        s.reserve = reserve(mapped);
        s.mapped = mapped;
        s.reserve_unmet = true;
        return Ok(s);
    };
    s.reserve = reserve(mapped);
    s.mapped = mapped;
    s.original_room = r.room;
    let prior = before.as_ref().map(|b| b.values());
    s.before = Some(prior.unwrap_or(Values {
        streams: o.streams,
        capacity: o.capacity,
        cache: r.cache,
    }));
    s.reduced = prior.is_none_or(|b| b != s.values());
    Ok(s)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{Config, Kind};
    use crate::fields::Problem;
    use crate::native_admission::{AdmissionError, Backend, Options, Plan};
    use crate::state_layout::Layout;

    const GIB: u64 = 1 << 30;

    fn mapped() -> u64 {
        (35.76_f64 * (1u64 << 30) as f64) as u64
    }

    const PACKS: [(&str, f64); 3] = [
        ("Ultra4.50", 26.92),
        ("Pro4.00", 25.04),
        ("Micro2.00", 17.53),
    ];

    /// Upstream `mapped_fallback_test.zig:13  weight(pack)`: rounded pack
    /// totals with the TFP6 scratch flag.
    fn pack_weight(total: f64) -> Weights {
        let base = (total * (1u64 << 30) as f64) as u64;
        Weights {
            fixed: base - 248_320 * 2048 * 2 + 40 * 3 * 257 * 40,
            tfp6: true,
        }
    }

    fn weights() -> Weights {
        pack_weight(26.92)
    }

    /// Mirrors `mapped_admission_test.zig:13` `ultra`: a conditional Ultra
    /// geometry from the native-dense fixture, without device allocation.
    fn ultra() -> Config {
        let mut p = Problem::new();
        let mut c = crate::config::parse(
            include_bytes!("../tests/fixtures/native-dense.json"),
            &mut p,
        )
        .expect("the fixture admits");
        c.hidden = 2048;
        c.vocab = 248320;
        c.layers = 40;
        c.intermediate = 512;
        c.experts = 256;
        c.top_k = 8;
        c.context = 262144;
        c.streams = 4;
        c.lowrank = 256;
        c.heads = 16;
        c.kv_heads = 2;
        c.head_dim = 256;
        c.key_heads = 16;
        c.value_heads = 32;
        c.key_dim = 128;
        c.value_dim = 128;
        c.index_heads = 4;
        c.index_dim = 128;
        c.index_budget = 2048;
        c.index_ratio = 4;
        c.rotary = 64;
        c.ple_dim = 2048;
        c.ple_conv = 4;
        c.ngram = 3;
        c.ple.fill(false);
        c.ple[1] = true;
        c.ple_count = 1;
        for (i, kind) in c.kinds[..40].iter_mut().enumerate() {
            *kind = if i % 4 == 3 {
                Kind::IndexedAttention
            } else {
                Kind::LinearAttention
            };
        }
        c
    }

    fn request(ram: u64) -> Request {
        let room = ram * 3 / 4 - 2 * GIB;
        Request {
            physical: Physical::new(ram),
            room,
            cache: (8 * GIB).min(room / 10),
            ..Request::default()
        }
    }

    fn options(r: Request) -> Options<'static> {
        Options {
            capacity: 262144,
            streams: 8,
            budget: r.room,
            ..Options::default()
        }
    }

    fn held(c: &Config, s: &Selection) -> u64 {
        s.plan.device
            + s.cache
            + draw_bytes(c.vocab, s.plan.rows, s.options.streams).unwrap() as u64
    }

    fn expect_reserve(c: &Config, s: &Selection, r: Request) {
        assert!(held(c, s) <= r.physical.ram - r.physical.margin - reserve(mapped()));
        assert_eq!(
            Layout::of(c, s.options.capacity).unwrap().device_bytes(16).unwrap(),
            s.plan.state
        );
        assert_eq!(s.options.window, 16);
        assert_eq!(weights().at_rows(s.plan.rows), s.plan.weights);
    }

    fn smaller64(c: &Config) {
        let mut p = Problem::new();
        let r = request(64 * GIB);
        let o = options(r);
        let old = legacy(c, weights(), &o, r, &mut p).unwrap();
        let s = select(c, Backend::Metal, weights(), &o, r, mapped(), &mut p).unwrap();
        assert!(held(c, &old) > room(r, mapped()));
        assert!(s.options.streams < old.options.streams);
        assert_eq!(old.options.capacity, s.options.capacity);
        assert_eq!(old.cache, s.cache);
        assert!(s.reduced);
        expect_reserve(c, &s, r);
    }

    /// Mirrors `mapped_fallback_test.zig:18` test "Qwen4 mapped admission: no
    /// new refusals across Ultra Pro Micro and 36 through 256 GiB". The
    /// Ultra fixture (`fixtures/ultra-pinned.json`) is the pinned checkpoint
    /// config; profiles sweep the indexed-attention interval and the 32K
    /// context branch, and every mapped fallback must warn, preserve the
    /// original GPU-only plan and values, and keep the state layout pinned.
    #[test]
    fn qwen4_mapped_admission_no_new_refusals_across_ultra_pro_micro_and_36_through_256_gib() {
        let mut p = Problem::new();
        let mut c = crate::config::parse(
            include_bytes!("../tests/fixtures/ultra-pinned.json"),
            &mut p,
        )
        .expect("the pinned Ultra fixture admits");
        let trained = c.context;
        let mut failures = 0usize;
        let mut fallbacks = 0usize;
        for profile in [0usize, 8, 4, 8192] {
            let interval = if profile == 0 || profile == 8192 {
                4
            } else {
                profile
            };
            c.context = if profile == 0 || profile == 8192 {
                trained
            } else {
                262_144
            };
            for (i, kind) in c.kinds[..40].iter_mut().enumerate() {
                *kind = if i % interval == interval - 1 {
                    Kind::IndexedAttention
                } else {
                    Kind::LinearAttention
                };
            }
            for &(pack, total) in &PACKS {
                for gib in [36u64, 48, 64, 96, 128, 256] {
                    let room = gib * GIB * 3 / 4 - 2 * GIB;
                    let r = Request {
                        physical: Physical::new(gib * GIB),
                        room,
                        cache: (8 * GIB).min(room / 10),
                        context_fixed: profile == 8192,
                        ..Request::default()
                    };
                    let o = Options {
                        capacity: if profile == 8192 { 8192 } else { c.context },
                        streams: 8,
                        budget: room,
                        ..Options::default()
                    };
                    let before = match legacy(&c, pack_weight(total), &o, r, &mut p) {
                        Ok(selection) => Some(selection),
                        Err(AdmissionError::Qwen4PathDoesNotFit) => None,
                        Err(err) => panic!("legacy refused unexpectedly: {err}"),
                    };
                    let after = match select(&c, Backend::Metal, pack_weight(total), &o, r, mapped(), &mut p) {
                        Ok(selection) => selection,
                        Err(AdmissionError::Qwen4PathDoesNotFit) => {
                            if before.is_some() {
                                eprintln!(
                                    "PACK {pack} RAM {gib} indexed {} cap {}: legacy loads, candidate refuses",
                                    40 / interval,
                                    o.capacity
                                );
                                failures += 1;
                            }
                            continue;
                        }
                        Err(err) => panic!("select refused unexpectedly: {err}"),
                    };
                    let held = held(&c, &after);
                    let kept = held <= r.physical.ram - r.physical.margin - reserve(mapped());
                    let warned = after.describe().contains("prefill may read from disk");
                    if !kept {
                        fallbacks += 1;
                        if !warned || before.is_none() {
                            failures += 1;
                        }
                        if let Some(old) = before {
                            assert_eq!(old.plan, after.plan);
                            assert_eq!(old.values(), after.values());
                        }
                    } else {
                        assert!(!warned);
                    }
                    assert_eq!(
                        Layout::of(&c, after.options.capacity)
                            .unwrap()
                            .device_bytes(16)
                            .unwrap(),
                        after.plan.state
                    );
                    assert_eq!(16, after.options.window);
                    if gib == 64 && profile == 4 && pack == "Ultra4.50" {
                        assert_eq!(1, after.options.streams);
                        assert_eq!(262_144, after.options.capacity);
                        assert_eq!(4_939_212_390, after.cache);
                        assert_eq!(40_239_522_149, held);
                    }
                }
            }
        }
        assert!(fallbacks > 0);
        assert_eq!(0, failures);
    }

    /// Mirrors `mapped_fallback_test.zig:70` test "Qwen4 mapped admission:
    /// preserve original refusal when even the GPU-only plan cannot fit".
    #[test]
    fn qwen4_mapped_admission_preserve_original_refusal_when_even_the_gpu_only_plan_cannot_fit() {
        let c = ultra();
        let mut p = Problem::new();
        let r = Request {
            physical: Physical::new(32 * GIB),
            room: 22 * GIB,
            cache: 2 * GIB,
            ..Request::default()
        };
        let o = Options {
            capacity: c.context,
            streams: 8,
            budget: r.room,
            ..Options::default()
        };
        assert!(matches!(
            legacy(&c, pack_weight(PACKS[0].1), &o, r, &mut p),
            Err(AdmissionError::Qwen4PathDoesNotFit)
        ));
        assert!(matches!(
            select(&c, Backend::Metal, pack_weight(PACKS[0].1), &o, r, mapped(), &mut p),
            Err(AdmissionError::Qwen4PathDoesNotFit)
        ));
    }

    /// Mirrors `mapped_admission_test.zig:74` test "Qwen4 mapped admission: 64
    /// GiB leaves the lexical reserve by reducing automatic lanes first".
    #[test]
    fn qwen4_mapped_admission_64_gib_leaves_the_lexical_reserve_by_reducing_automatic_lanes_first() {
        let c = ultra();
        smaller64(&c);
    }

    /// Mirrors `mapped_admission_test.zig:79` test "Qwen4 mapped admission:
    /// explicit settings remain fixed while the automatic companion reserves
    /// RAM".
    #[test]
    fn qwen4_mapped_admission_explicit_settings_remain_fixed_while_the_automatic_companion_reserves_ram() {
        let c = ultra();
        let mut p = Problem::new();
        let mut r = request(64 * GIB);
        r.parallel_fixed = true;
        r.context_fixed = true;
        r.cache_fixed = true;
        let mut o = options(r);
        o.streams = 2;
        let old = legacy(&c, weights(), &o, r, &mut p).unwrap();
        let s = select(&c, Backend::Metal, weights(), &o, r, mapped(), &mut p).unwrap();
        assert_eq!(old.plan, s.plan);
        assert_eq!(old.values(), s.values());
        assert!(s.reserve_unmet);
        o.streams = 8;
        assert!(matches!(
            select(&c, Backend::Metal, weights(), &o, r, mapped(), &mut p),
            Err(AdmissionError::Qwen4PathDoesNotFit)
        ));
        smaller64(&c);
    }

    /// Mirrors `mapped_admission_test.zig:98` test "Qwen4 mapped admission: 256
    /// GiB is unchanged while the 64 GiB companion reserves RAM".
    #[test]
    fn qwen4_mapped_admission_256_gib_is_unchanged_while_the_64_gib_companion_reserves_ram() {
        let c = ultra();
        let mut p = Problem::new();
        for ram in [96u64, 128, 256, 512] {
            let r = request(ram * GIB);
            let o = options(r);
            let old = legacy(&c, weights(), &o, r, &mut p).unwrap();
            let s = select(&c, Backend::Metal, weights(), &o, r, mapped(), &mut p).unwrap();
            assert_eq!(old, s);
        }
        smaller64(&c);
    }

    /// Mirrors `mapped_admission_test.zig:109` test "Qwen4 mapped admission:
    /// retention shrinks before automatic context and fixed lanes stay fixed".
    #[test]
    fn qwen4_mapped_admission_retention_shrinks_before_automatic_context_and_fixed_lanes_stay_fixed() {
        let c = ultra();
        let mut p = Problem::new();
        let mut r = request(64 * GIB);
        r.parallel_fixed = true;
        let mut o = options(r);
        o.streams = 1;
        let old = legacy(&c, weights(), &o, r, &mut p).unwrap();
        r.physical.ram =
            held(&c, &old) - r.cache / 2 + r.physical.margin + reserve(mapped());
        let s = select(&c, Backend::Metal, weights(), &o, r, mapped(), &mut p).unwrap();
        assert_eq!(o.capacity, s.options.capacity);
        assert_eq!(o.streams, s.options.streams);
        assert!(s.cache < r.cache && s.cache > 0);
        expect_reserve(&c, &s, r);
    }

    /// Mirrors `mapped_admission_test.zig:125` test "Qwen4 mapped admission:
    /// context changes last and uses the largest fitting capacity".
    #[test]
    fn qwen4_mapped_admission_context_changes_last_and_uses_the_largest_fitting_capacity() {
        let mut c = ultra();
        c.context = 1048576;
        let mut p = Problem::new();
        let r = request(64 * GIB);
        let mut o = options(r);
        o.capacity = c.context;
        let s = select(&c, Backend::Metal, weights(), &o, r, mapped(), &mut p).unwrap();
        assert_eq!(s.options.streams, 1);
        assert_eq!(s.cache, 0);
        assert!(s.options.capacity < c.context);
        expect_reserve(&c, &s, r);
        let mut next = s.options.clone();
        next.capacity += 1;
        assert!(matches!(
            Plan::make(&c, Backend::Metal, s.plan.weights, &next, &mut p),
            Err(AdmissionError::Qwen4PathDoesNotFit)
        ));
        let mut fixed = r;
        fixed.context_fixed = true;
        assert!(matches!(
            select(&c, Backend::Metal, weights(), &o, fixed, mapped(), &mut p),
            Err(AdmissionError::Qwen4PathDoesNotFit)
        ));
    }

    /// Mirrors `mapped_admission_test.zig:145` test "Qwen4 mapped admission:
    /// fixed retention and context survive pressure without a new refusal".
    #[test]
    fn qwen4_mapped_admission_fixed_retention_and_context_survive_pressure_without_a_new_refusal() {
        let c = ultra();
        let mut p = Problem::new();
        let mut r = request(64 * GIB);
        r.context_fixed = true;
        r.cache_fixed = true;
        r.physical.ram = 32 * GIB;
        let o = options(r);
        let s = select(&c, Backend::Metal, weights(), &o, r, mapped(), &mut p).unwrap();
        let old = legacy(&c, weights(), &o, r, &mut p).unwrap();
        assert_eq!(old.plan, s.plan);
        assert_eq!(old.values(), s.values());
        assert!(s.reserve_unmet);
    }

    /// Mirrors `mapped_admission_test.zig:160` test "Qwen4 mapped admission:
    /// absent tables unknown RAM and CUDA retain their original plans".
    #[test]
    fn qwen4_mapped_admission_absent_tables_unknown_ram_and_cuda_retain_their_original_plans() {
        let c = ultra();
        let mut p = Problem::new();
        let mut r = request(64 * GIB);
        let o = options(r);
        let old = legacy(&c, weights(), &o, r, &mut p).unwrap();
        assert_eq!(
            old,
            select(&c, Backend::Metal, weights(), &o, r, 0, &mut p).unwrap()
        );
        r.physical.ram = 0;
        assert_eq!(
            old,
            select(&c, Backend::Metal, weights(), &o, r, mapped(), &mut p).unwrap()
        );
        r = request(256 * GIB);
        let o = options(r);
        let cu = select(&c, Backend::Cuda, weights(), &o, r, mapped(), &mut p).unwrap();
        let expected = Plan::make(&c, Backend::Cuda, weights().at_rows(128), &o, &mut p).unwrap();
        assert_eq!(expected, cu.plan);
        assert!(!cu.reduced);
        assert_eq!(reserve(0), 0);
        assert_eq!(reserve(4 * GIB), 4 * GIB);
        assert_eq!(reserve(10 * GIB), 8 * GIB);
        assert_eq!(
            reserve(u64::MAX),
            u64::MAX - u64::MAX / 3
        );
    }

    #[test]
    fn the_reservation_is_two_thirds_with_an_eight_gib_floor_capped_at_the_mapped_bytes() {
        // upstream exercises the formula from mapped_admission_test.zig; this walk pins it directly
        assert_eq!(reserve(0), 0);
        assert_eq!(reserve(3 << 30), 3 << 30); // under the floor: all of it
        assert_eq!(reserve(12 << 30), 8 << 30); // the floor
        assert_eq!(reserve(30 << 30), 20 << 30); // two thirds
    }

    #[test]
    fn the_room_takes_the_tightest_of_the_request_ram_margin_and_reservation() {
        let r = Request {
            physical: Physical::new(64 << 30),
            room: 32 << 30,
            ..Request::default()
        };
        // no mapped tables: the request's own room
        assert_eq!(room(r, 0), 32 << 30);
        // 12 GiB mapped reserves the 8 GiB floor: 64 - 2 - 8 = 54
        assert_eq!(room(r, 12 << 30), 32 << 30);
        // 48 GiB mapped reserves 32: 64 - 2 - 32 = 30
        assert_eq!(room(r, 48 << 30), 30 << 30);
        // an allocated figure subtracts too, saturating at zero
        let busy = Request {
            physical: Physical {
                allocated: 60 << 30,
                ..r.physical
            },
            ..r
        };
        assert_eq!(room(busy, 12 << 30), 0);
        // a zero RAM ignores the picture
        let no_ram = Request {
            physical: Physical::default(),
            ..r
        };
        assert_eq!(room(no_ram, 12 << 30), 32 << 30);
    }
}