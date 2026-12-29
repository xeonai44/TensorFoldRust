//! The real layer's gate: one backend's logits and routes against the float64
//! reference (`reference.rs`), one bound for all.
//!
//! Port of `zig/src/families/kolibri1/bound.zig` (233 lines). Host-only: the
//! gate reads the mapped checkpoint and the float64 reference, so no device is
//! needed.
//!
//! Labelled adaptations:
//! - Zig's `Allocator` parameters are dropped: outputs are owned `Vec`s and
//!   `Vec<Vec<_>>` replaces upstream's `[]const []u32` / `[]const []f64`.
//! - `std.debug.print` progress lines go to stderr with Rust `{:?}` slices and
//!   `{:.3e}` scientific formatting.
//! - `reference()` copies `ids` into the `Reference` (upstream borrows it).

use std::fmt;

use crate::config::Config;
use crate::fixture;
use crate::names::Map;
use crate::reference::{self, Fault, RefError, Routes, bf16_at};

/// A bf16 rounding the other way moves a value by an ulp, at most 2^-7 of it;
/// a threshold, not a worst case.
///
/// Upstream: `bound.zig:9  pub const ulp`.
pub const ULP: f64 = 1.0 / 128.0;
/// bf16 steps to the logits: normed input, qkv, q/k, P (CUDA), attention, o,
/// MoE input, act, MoE out, head input.
///
/// Upstream: `bound.zig:11  pub const logit_steps`.
pub const LOGIT_STEPS: u32 = 10;
/// First order, a step moves a row by at most an ulp of its largest value; steps
/// add (of the row's largest |logit|).
///
/// Upstream: `bound.zig:13  pub const logit_bound`.
pub const LOGIT_BOUND: f64 = LOGIT_STEPS as f64 * ULP;
/// Routes, empirical: the reference gap a swap may need, of the row's max
/// |router logit|; ~10x CUDA's 5.1e-4.
///
/// Upstream: `bound.zig:15  pub const gap_bound`.
pub const GAP_BOUND: f64 = 5e-3;

/// Plants just past the bound: the widest row's first logit, or a route swap
/// whose reference gap is past it.
///
/// Upstream: `bound.zig:18  pub const Plant`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Plant {
    None,
    Logit,
    Route,
}

/// Why the gate refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BoundError {
    Ref(RefError),
    NoScaleToPlantOn,
    NoGapPastTheBound,
}

impl BoundError {
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            BoundError::Ref(e) => e.name(),
            BoundError::NoScaleToPlantOn => "NoScaleToPlantOn",
            BoundError::NoGapPastTheBound => "NoGapPastTheBound",
        }
    }
}

impl fmt::Display for BoundError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

impl std::error::Error for BoundError {}

impl From<RefError> for BoundError {
    fn from(e: RefError) -> Self {
        BoundError::Ref(e)
    }
}

/// The reference's own run: every layer's picks and fp32 keys, and the logits
/// on its own routes.
///
/// Upstream: `bound.zig:21  pub const Reference`.
pub struct Reference<'a> {
    pub map: &'a Map<'a>,
    pub c: Config,
    pub ids: Vec<u32>,
    /// `[layer][row * (top_k + 1)]`
    pub picks: Vec<Vec<u32>>,
    /// `[layer][row * experts]`
    pub keys: Vec<Vec<f64>>,
    /// `[row * vocab]`
    pub logits: Vec<f64>,
}

/// The reference's own run, recording picks and keys.
///
/// Upstream: `bound.zig:30  pub fn reference`.
///
/// # Errors
/// [`RefError`] from the float64 reference.
pub fn reference<'a>(map: &'a Map<'a>, c: &Config, ids: &[u32]) -> Result<Reference<'a>, RefError> {
    let n = ids.len();
    let mut picks = Vec::with_capacity(c.layers);
    let mut keys = Vec::with_capacity(c.layers);
    for _ in 0..c.layers {
        picks.push(vec![0u32; n * (c.top_k + 1)]);
        keys.push(vec![0.0f64; n * c.experts]);
    }
    let out = reference::run_with(
        map,
        c,
        ids,
        Routes {
            picks: Some(&mut picks),
            keys: Some(&mut keys),
            force: None,
            fault: Fault::None,
        },
    )?;
    Ok(Reference {
        map,
        c: c.clone(),
        ids: ids.to_vec(),
        picks,
        keys,
        logits: out.logits,
    })
}

/// The gap bound for one row, in the reference's key units.
///
/// Upstream: `bound.zig:43  pub fn gapBound`.
#[must_use]
pub fn gap_bound(r: &Reference<'_>, layer: usize, row: usize) -> f64 {
    let e = r.c.experts;
    let bias = r.map.layers[layer].bias.as_ref().expect("bias");
    let mut most: f64 = 0.0;
    for (i, &k) in r.keys[layer][row * e..row * e + e].iter().enumerate() {
        most = most.max((k - bf16_at(bias, i)).abs());
    }
    GAP_BOUND * most
}

/// The reference gap `route` needs: its largest order inversion or omitted key
/// over its lowest pick (<= 0: its own).
///
/// Upstream: `bound.zig:51  pub fn need`.
#[must_use]
pub fn need(r: &Reference<'_>, layer: usize, row: usize, route: &[u32]) -> f64 {
    let c = &r.c;
    let ky = &r.keys[layer][row * c.experts..row * c.experts + c.experts];
    let picked = &route[..c.top_k];
    if route[c.top_k] != c.experts as u32 {
        return f64::INFINITY;
    }
    let mut low = f64::INFINITY;
    let mut worst = f64::NEG_INFINITY;
    for &e in picked {
        let e = e as usize;
        if e >= c.experts {
            return f64::INFINITY;
        }
        if low != f64::INFINITY {
            worst = worst.max(ky[e] - low);
        }
        low = low.min(ky[e]);
    }
    for (e, &k) in ky.iter().enumerate() {
        if !picked.contains(&(e as u32)) {
            worst = worst.max(k - low);
        }
    }
    worst
}

/// Every row whose route in `got` differs from `want`'s, with each one's
/// reference gap; returns how many are past.
///
/// Upstream: `bound.zig:70  pub fn flips`.
pub fn flips(r: &Reference<'_>, name: &str, got: &[u32], want: &[u32], info: bool) -> usize {
    let n = r.ids.len();
    let slots = r.c.top_k + 1;
    let mut past: usize = 0;
    let mut count: usize = 0;
    let mut worst: f64 = 0.0; // the largest gap needed, of the row's largest |router logit|
    for i in 0..got.len() / slots {
        let x = &got[i * slots..(i + 1) * slots];
        let y = &want[i * slots..(i + 1) * slots];
        if x == y {
            continue;
        }
        count += 1;
        let lim = gap_bound(r, i / n, i % n);
        let gx = need(r, i / n, i % n, x);
        if gx.is_nan() || gx >= lim {
            past += 1;
        }
        worst = worst.max(gx / lim * GAP_BOUND);
        eprintln!(
            "  {} flip layer {} row {}: {:?} for {:?}, reference gap {:.3e} (other {:.3e}), bound {:.3e}{}",
            name,
            i / n,
            i % n,
            x,
            y,
            gx.max(0.0),
            need(r, i / n, i % n, y).max(0.0),
            lim,
            if gx < lim { "" } else { " PAST THE BOUND" }
        );
    }
    eprintln!(
        "{} {}: {} route flips, {} past the bound; largest gap needed {:.3e} of the row's largest |router logit| (bound {:.3e})",
        if info {
            "info"
        } else if past == 0 {
            "PASS"
        } else {
            "FAIL"
        },
        name,
        count,
        past,
        worst,
        GAP_BOUND
    );
    past
}

fn row_max(y: &[f64]) -> f64 {
    let mut most: f64 = 0.0;
    for &v in y {
        most = most.max(v.abs());
    }
    most
}

fn index_of_max_f32(y: &[f32]) -> usize {
    let mut at = 0usize;
    let mut most = y[0];
    for (i, &v) in y.iter().enumerate().skip(1) {
        if v > most {
            most = v;
            at = i;
        }
    }
    at
}

fn index_of_max_f64(y: &[f64]) -> usize {
    let mut at = 0usize;
    let mut most = y[0];
    for (i, &v) in y.iter().enumerate().skip(1) {
        if v > most {
            most = v;
            at = i;
        }
    }
    at
}

/// One arm: routes against the reference's keys, logits against the reference
/// run on the arm's own routes.
///
/// Upstream: `bound.zig:92  pub fn judge`.
///
/// # Errors
/// [`BoundError::NoScaleToPlantOn`] or [`BoundError::NoGapPastTheBound`] when a
/// planted fault has nothing to plant on, or a [`RefError`] from the forced run.
pub fn judge(
    r: &Reference<'_>,
    name: &str,
    logits: &[f32],
    routes: &[u32],
    plant: Plant,
) -> Result<bool, BoundError> {
    let c = &r.c;
    let n = r.ids.len();
    let slots = c.top_k + 1;
    // an invalid route first: forced, the reference would index past the experts
    if let Some(w) = fixture::bad_route(routes, n, c.top_k, c.experts, &c.dense[..c.layers]) {
        eprintln!(
            "FAIL {}: layer {} row {} is not a route",
            name, w.layer, w.row
        );
        return Ok(false);
    }
    let mut same = true;
    let mut forced: Vec<Vec<u32>> = Vec::with_capacity(c.layers);
    for l in 0..c.layers {
        let slice = routes[l * n * slots..(l + 1) * n * slots].to_vec();
        same = same && slice == r.picks[l];
        forced.push(slice);
    }
    let want = if same {
        r.logits.clone()
    } else {
        reference::run_with(
            r.map,
            c,
            &r.ids,
            Routes {
                picks: None,
                keys: None,
                force: Some(&forced),
                fault: Fault::None,
            },
        )?
        .logits
    };
    let mut got = logits.to_vec();
    if plant == Plant::Logit {
        // on the row with the largest scale, so an all-zero row cannot hide it
        let mut at: usize = 0;
        for row in 0..n {
            if row_max(&want[row * c.vocab..(row + 1) * c.vocab])
                > row_max(&want[at * c.vocab..(at + 1) * c.vocab])
            {
                at = row;
            }
        }
        let scale = row_max(&want[at * c.vocab..(at + 1) * c.vocab]);
        if scale.is_nan() || scale <= 0.0 {
            return Err(BoundError::NoScaleToPlantOn);
        }
        got[at * c.vocab] = (want[at * c.vocab] + LOGIT_BOUND * scale * 1.001) as f32;
    }
    let rt = if plant == Plant::Route {
        plant_route(r, routes)?
    } else {
        routes.to_vec()
    };
    let mut mine: Vec<u32> = Vec::new();
    for p in &r.picks {
        mine.extend_from_slice(p);
    }
    let past = flips(r, &format!("{name} routes vs f64"), &rt, &mine, false);
    let mut worst: f64 = 0.0;
    let mut over: usize = 0;
    let mut tokens: usize = 0;
    for row in 0..n {
        let x = &got[row * c.vocab..(row + 1) * c.vocab];
        let y = &want[row * c.vocab..(row + 1) * c.vocab];
        let mut err: f64 = 0.0;
        let mut finite = true;
        for (&u, &v) in x.iter().zip(y.iter()) {
            finite = finite && u.is_finite() && v.is_finite();
            err = err.max((f64::from(u) - v).abs());
        }
        let scale = row_max(y);
        if !finite || err > LOGIT_BOUND * scale {
            over += 1;
        }
        worst = worst.max(if !finite {
            f64::INFINITY
        } else if err == 0.0 {
            0.0
        } else {
            err / scale
        });
        tokens += usize::from(index_of_max_f32(x) != index_of_max_f64(y));
    }
    eprintln!(
        "{} {} logits vs f64: worst row error {:.3e} of the row's largest |logit| (bound {:.3e}), {} of {} rows past; top-1 differs from the reference's on {} rows; reference on {} routes",
        if over == 0 { "PASS" } else { "FAIL" },
        name,
        worst,
        LOGIT_BOUND,
        over,
        n,
        tokens,
        if same { "its own" } else { "the backend's" }
    );
    Ok(past == 0 && over == 0)
}

/// A bug class run in float64 (`reference::Fault`) judged as a backend's arm:
/// true when the bound lets it pass.
///
/// Upstream: `bound.zig:148  pub fn simulate`.
///
/// # Errors
/// [`BoundError`] from the reference run or route validation.
pub fn simulate(r: &Reference<'_>, fault: Fault) -> Result<bool, BoundError> {
    let c = &r.c;
    let n = r.ids.len();
    let slots = c.top_k + 1;
    let mut picks = Vec::with_capacity(c.layers);
    for _ in 0..c.layers {
        picks.push(vec![0u32; n * slots]);
    }
    let out = reference::run_with(
        r.map,
        c,
        &r.ids,
        Routes {
            picks: Some(&mut picks),
            keys: None,
            force: None,
            fault,
        },
    )?;
    let flat: Vec<u32> = picks.into_iter().flatten().collect();
    let lg: Vec<f32> = out.logits.iter().map(|&y| y as f32).collect();
    judge(r, &format!("fault {fault}"), &lg, &flat, Plant::None)
}

/// Layer 0: the row and slot whose swap to the reference's best omitted expert
/// needs the smallest gap past the bound.
///
/// Upstream: `bound.zig:167  fn plantRoute`.
fn plant_route(r: &Reference<'_>, routes: &[u32]) -> Result<Vec<u32>, BoundError> {
    let c = &r.c;
    let slots = c.top_k + 1;
    let mut rt = routes.to_vec();
    let mut try_route = vec![0u32; slots];
    let mut best: Option<[usize; 3]> = None;
    let mut best_gap = f64::INFINITY;
    for row in 0..r.ids.len() {
        let ky = &r.keys[0][row * c.experts..row * c.experts + c.experts];
        let p = &r.picks[0][row * slots..row * slots + slots];
        let mut out: Option<u32> = None; // the reference's best key it left out
        for (e, &k) in ky.iter().enumerate() {
            if !p[..c.top_k].contains(&(e as u32)) && out.is_none_or(|o| k > ky[o as usize]) {
                out = Some(e as u32);
            }
        }
        let Some(out) = out else {
            continue; // top_k == experts: nothing omitted
        };
        for j in 0..c.top_k {
            try_route[..slots].copy_from_slice(p);
            try_route[j] = out;
            let gap = need(r, 0, row, &try_route);
            if gap >= gap_bound(r, 0, row) && gap < best_gap {
                best_gap = gap;
                best = Some([row, j, out as usize]);
            }
        }
    }
    let at = best.ok_or(BoundError::NoGapPastTheBound)?;
    let base = at[0] * slots;
    rt[base..base + slots].copy_from_slice(&r.picks[0][base..base + slots]);
    rt[base + at[1]] = at[2] as u32;
    eprintln!(
        "  planted: layer 0 row {} slot {} gets expert {}, reference gap {:.3e}",
        at[0], at[1], at[2], best_gap
    );
    Ok(rt)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixture::{self, Shape};
    use crate::names;
    use tensorfold_core::checkpoint::Checkpoint;

    fn read_config(dir: &std::path::Path) -> Config {
        let text = std::fs::read_to_string(dir.join("config.json")).expect("config");
        let mut why = crate::config::Why::default();
        let c = crate::config::parse(&text, &mut why).expect("parse config");
        crate::config::check_shapes(&c, &mut why).expect("shapes");
        c
    }

    /// Upstream: `bound.zig:199  test "Kolibri bound: a flip inside the gap bound passes, one past it and a logit past the bound fail"`.
    #[test]
    fn kolibri_bound_a_flip_inside_the_gap_bound_passes_one_past_it_and_a_logit_past_the_bound_fail()
     {
        let tmp = fixture::TempDir::new();
        let s = Shape {
            full: &[false],
            experts: 8,
            top_k: 2,
            vocab: 32,
            hidden: 128,
            heads: 4,
            kv_heads: 1,
            width: 128,
            eos: 31,
            ..Shape::default()
        };
        fixture::write(tmp.path(), s).expect("write fixture");
        let c = read_config(tmp.path());
        let ck = Checkpoint::open(tmp.path()).expect("open checkpoint");
        let m = names::map(&ck, &c).expect("map names");
        let r = reference(&m, &c, &[3, 9, 4, 27, 1, 30]).expect("reference");
        let lg: Vec<f32> = r.logits.iter().map(|&y| y as f32).collect();
        assert!(judge(&r, "same", &lg, &r.picks[0], Plant::None).expect("judge same"));
        assert!(!judge(&r, "logit", &lg, &r.picks[0], Plant::Logit).expect("judge logit"));
        assert!(!judge(&r, "route", &lg, &r.picks[0], Plant::Route).expect("judge route"));
        assert!(!simulate(&r, Fault::KvShift).expect("simulate kv_shift"));
        let mut swapped = r.picks[0].clone();
        swapped.swap(0, 1); // row 0's two picks swapped: the gap between them decides
        let k = &r.keys[0][..c.experts];
        assert_eq!(
            need(&r, 0, 0, &swapped[..3]),
            k[swapped[1] as usize] - k[swapped[0] as usize]
        );
        assert_eq!(
            flips(&r, "swap", &swapped, &r.picks[0], true),
            usize::from({
                let gap = k[swapped[1] as usize] - k[swapped[0] as usize];
                gap.is_nan() || gap >= gap_bound(&r, 0, 0)
            })
        );
        // the second pick and the best omitted expert: both slot pairs look
        // close, but the dropped top pick decides
        let mut out: u32 = 0;
        for e in 0..c.experts {
            let e = e as u32;
            if e != swapped[0]
                && e != swapped[1]
                && (out == swapped[0] || out == swapped[1] || k[e as usize] > k[out as usize])
            {
                out = e;
            }
        }
        assert_eq!(
            need(&r, 0, 0, &[swapped[0], out, 8]),
            k[swapped[1] as usize] - k[out as usize]
        );
    }
}
