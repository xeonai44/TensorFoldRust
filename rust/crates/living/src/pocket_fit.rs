//! A pocket neuron's input weights by Adam on squared hinges: at least 1 on
//! its fact's rows, below zero elsewhere.
//!
//! Port of `zig/src/living/pocket_fit.zig` (286 lines). The 8-lane vector
//! accumulation is written lane by lane, in Zig's order.

use crate::subspace;

/// relu^2's margin: how far below zero a neuron sits on rows it stays silent
/// on.
///
/// Upstream: `pocket_fit.zig:5  pub const margin`.
pub const MARGIN: f32 = 0.25;

/// Adam steps fitting a neuron's input weights.
///
/// Upstream: `pocket_fit.zig:6  pub const fit_steps`.
pub const FIT_STEPS: usize = 500;

/// Their step, the inputs scaled to unit length.
///
/// Upstream: `pocket_fit.zig:7  pub const fit_rate`.
pub const FIT_RATE: f32 = 0.01;

/// A read row to the open fact: a key row of a learned, held-out or other
/// prompt, any other row, or left free.
///
/// Upstream: `pocket_fit.zig:10  pub const Kind`.
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Fact = 0,
    Held = 1,
    Steady = 2,
    Other = 3,
    None = 4,
}

/// One MoE layer's fit: how its neuron's input product sits on each kind of
/// row.
///
/// Upstream: `pocket_fit.zig:13  pub const Fit`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Fit {
    /// The lowest over the fact's own questions.
    pub fact_least: f32,
    /// The share of them at 0.5 or more.
    pub fact_on: f32,
    pub held_mean: f32,
    pub held_on: f32,
    /// The highest over other prompts' first reply rows.
    pub steady_most: f32,
    /// The highest over every other row read.
    pub other_most: f32,
    /// Rows it must stay silent on where it is above zero.
    pub fires: usize,
}

/// One slot's read rows and where they sit.
///
/// Upstream: `pocket_fit.zig:24  fitLayer`'s parameters.
#[derive(Clone, Copy, Debug)]
pub struct SlotRows<'a> {
    /// The read rows, `slots` side by side.
    pub rows: &'a [u16],
    pub kinds: &'a [Kind],
    pub slots: usize,
    pub j: usize,
    pub d: usize,
    pub below: f32,
}

/// How a fit runs.
///
/// Upstream: `pocket_fit.zig:46  fit`'s parameters besides the data.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FitSettings {
    /// Start from `u` (scaled) instead of a fresh direction.
    pub warm: bool,
    pub steps: usize,
    /// The first rows kept fixed.
    pub fixed: usize,
    pub below: f32,
}

impl Default for FitSettings {
    fn default() -> FitSettings {
        FitSettings {
            warm: false,
            steps: FIT_STEPS,
            fixed: 0,
            below: MARGIN,
        }
    }
}

/// Slot j's neuron fitted on its read rows.
///
/// Upstream: `pocket_fit.zig:24  pub fn fitLayer`. Upstream's allocation
/// failure path (zeroed weights, a saturated `fires`) cannot happen in Rust.
pub fn fit_layer(slot: SlotRows<'_>, u: &mut [f32], out: &mut Fit) {
    let xs: Vec<&[u16]> = (0..slot.kinds.len())
        .map(|i| &slot.rows[(i * slot.slots + slot.j) * slot.d..][..slot.d])
        .collect();
    *out = fit(
        &xs,
        slot.kinds,
        slot.d,
        u,
        FitSettings {
            below: slot.below,
            ..FitSettings::default()
        },
    );
}

/// Fits `u` on `xs` (from `u` if `warm`): at least 1 on fact rows, at most
/// `-below` elsewhere; first `fixed` rows kept.
///
/// Upstream: `pocket_fit.zig:46  pub fn fit`.
pub fn fit(
    xs: &[&[u16]],
    kinds: &[Kind],
    d: usize,
    u: &mut [f32],
    settings: FitSettings,
) -> Fit {
    let FitSettings {
        warm,
        steps,
        fixed,
        below,
    } = settings;
    let n = kinds.len();
    let mut scale: f32 = 0.0;
    for x in xs {
        scale += squares(x).sqrt();
    }
    scale /= n.max(1) as f32;
    let inv = 1.0 / scale;
    let mut counts = [0f32; 5];
    for k in kinds {
        counts[*k as usize] += 1.0;
    }
    let mut mean_fact = vec![0f32; d];
    let mut mean_rest = vec![0f32; d];
    let mut m = vec![0f32; d];
    let mut v = vec![0f32; d];
    let mut g = vec![0f32; d];
    let mut parts = vec![0f32; 3 * d];
    if warm {
        for o in u.iter_mut() {
            *o *= scale;
        }
    } else {
        // a start: the fact's mean less the mean of the rows it stays silent
        // on, sized so the fact's mean is 1
        for (k, x) in kinds.iter().zip(xs) {
            match k {
                Kind::Fact => axpy_row(&mut mean_fact, inv / counts[0].max(1.0), x),
                Kind::Steady | Kind::Other => {
                    axpy_row(&mut mean_rest, inv / (counts[2] + counts[3]).max(1.0), x)
                }
                Kind::Held | Kind::None => {}
            }
        }
        for o in 0..d {
            u[o] = mean_fact[o] - mean_rest[o];
        }
        let at_fact = subspace::dot(u, &mean_fact);
        if at_fact > 0.0 {
            for o in u.iter_mut() {
                *o /= at_fact;
            }
        }
    }
    let mut basis = vec![0f32; 2 * fixed * d];
    let (fixed_basis, own) = basis.split_at_mut(fixed * d);
    for i in 0..fixed {
        for (o, b) in own[i * d..][..d].iter_mut().zip(xs[i]) {
            *o = bf(*b) * inv;
        }
    }
    let rank = orthonormal(fixed_basis, own, d);
    for s in 1..steps + 1 {
        // each kind weighed by its rows on the wrong side only: a few rows
        // that still slip are pushed as hard as many
        parts.fill(0.0);
        let mut wrong = [0f32; 3];
        for (k, x) in kinds.iter().zip(xs) {
            let z = dot_row(u, x) * inv;
            match k {
                Kind::Fact => {
                    if z < 1.0 {
                        wrong[0] += 1.0;
                        axpy_row(&mut parts[0..d], -2.0 * (1.0 - z), x);
                    }
                }
                Kind::Steady | Kind::Other => {
                    if z > -below {
                        let at = if *k == Kind::Steady { 1 } else { 2 };
                        wrong[at] += 1.0;
                        axpy_row(&mut parts[at * d..][..d], 2.0 * (z + below), x);
                    }
                }
                Kind::Held | Kind::None => {}
            }
        }
        g.fill(0.0);
        for at in 0..3 {
            subspace::axpy(&mut g, inv / wrong[at].max(1.0), &parts[at * d..][..d]);
        }
        let tt = s as f32;
        for o in 0..d {
            let gg = g[o] + 2e-4 * u[o];
            m[o] = 0.9 * m[o] + 0.1 * gg;
            v[o] = 0.999 * v[o] + 0.001 * gg * gg;
            g[o] = FIT_RATE * (m[o] / (1.0 - 0.9f32.powf(tt)))
                / ((v[o] / (1.0 - 0.999f32.powf(tt))).sqrt() + 1e-8);
        }
        // the step, less its part along the fixed rows' span
        for j in 0..rank {
            let b = &fixed_basis[j * d..][..d];
            let along = subspace::dot(&g, b);
            subspace::axpy(&mut g, -along, b);
        }
        for (ui, st) in u.iter_mut().zip(&g) {
            *ui -= st;
        }
    }
    let mut f = Fit {
        fact_least: f32::INFINITY,
        steady_most: f32::NEG_INFINITY,
        other_most: f32::NEG_INFINITY,
        ..Fit::default()
    };
    for (k, x) in kinds.iter().zip(xs) {
        let zi = dot_row(u, x) * inv;
        match k {
            Kind::Fact => {
                f.fact_least = f.fact_least.min(zi);
                f.fact_on += (zi >= 0.5) as u8 as f32;
            }
            Kind::Held => {
                f.held_mean += if zi > 0.0 { zi * zi } else { 0.0 };
                f.held_on += (zi >= 0.5) as u8 as f32;
            }
            Kind::Steady => {
                f.steady_most = f.steady_most.max(zi);
                f.fires += (zi > 0.0) as usize;
            }
            Kind::Other => {
                f.other_most = f.other_most.max(zi);
                f.fires += (zi > 0.0) as usize;
            }
            Kind::None => {}
        }
    }
    f.fact_on /= counts[0].max(1.0);
    f.held_on /= counts[1].max(1.0);
    f.held_mean /= counts[1].max(1.0);
    for o in u.iter_mut() {
        *o /= scale;
    }
    f
}

/// A bf16 value widened to f32, exactly.
fn bf(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

/// Eight bf16 values widened to f32.
fn widen8(b: &[u16]) -> [f32; 8] {
    let mut out = [0f32; 8];
    for (o, x) in out.iter_mut().zip(&b[..8]) {
        *o = bf(*x);
    }
    out
}

/// a . b for f32 `a` and bf16 `b`: four sums of eight lanes, so no add waits
/// on the one before it.
fn dot_row(a: &[f32], b: &[u16]) -> f32 {
    let mut acc = [[0f32; 8]; 4];
    let mut i = 0;
    while i + 32 <= a.len() {
        for k in 0..4 {
            let w = widen8(&b[i + 8 * k..]);
            for l in 0..8 {
                acc[k][l] += a[i + 8 * k + l] * w[l];
            }
        }
        i += 32;
    }
    while i + 8 <= a.len() {
        let w = widen8(&b[i..]);
        for l in 0..8 {
            acc[0][l] += a[i + l] * w[l];
        }
        i += 8;
    }
    let mut com = [0f32; 8];
    for l in 0..8 {
        com[l] = (acc[0][l] + acc[1][l]) + (acc[2][l] + acc[3][l]);
    }
    let mut s: f32 = 0.0;
    for x in com {
        s += x;
    }
    while i < a.len() {
        s += a[i] * bf(b[i]);
        i += 1;
    }
    s
}

/// y += c b for bf16 `b`.
fn axpy_row(y: &mut [f32], c: f32, b: &[u16]) {
    let mut i = 0;
    while i + 8 <= y.len() {
        let w = widen8(&b[i..]);
        for l in 0..8 {
            y[i + l] += c * w[l];
        }
        i += 8;
    }
    while i < y.len() {
        y[i] += c * bf(b[i]);
        i += 1;
    }
}

/// b . b for bf16 `b`.
fn squares(b: &[u16]) -> f32 {
    let mut acc = [0f32; 8];
    let mut i = 0;
    while i + 8 <= b.len() {
        let x = widen8(&b[i..]);
        for l in 0..8 {
            acc[l] += x[l] * x[l];
        }
        i += 8;
    }
    let mut s: f32 = 0.0;
    for x in acc {
        s += x;
    }
    while i < b.len() {
        s += bf(b[i]) * bf(b[i]);
        i += 1;
    }
    s
}

/// An orthonormal basis of `rows` ([k, d]) into `basis` by Gram-Schmidt run
/// twice, rows in the span left out; its rank.
fn orthonormal(basis: &mut [f32], rows: &[f32], d: usize) -> usize {
    let mut rank = 0;
    for i in 0..rows.len() / d {
        let (head, tail) = basis.split_at_mut(rank * d);
        let q = &mut tail[..d];
        q.copy_from_slice(&rows[i * d..][..d]);
        let before = subspace::dot(q, q).sqrt();
        for _ in 0..2 {
            for j in 0..rank {
                let b = &head[j * d..][..d];
                let along = subspace::dot(q, b);
                subspace::axpy(q, -along, b);
            }
        }
        let len = subspace::dot(q, q).sqrt();
        if len <= 1e-3 * before {
            continue;
        }
        for e in q.iter_mut() {
            *e /= len;
        }
        rank += 1;
    }
    rank
}

/// a . b for f32 `a` and bf16 `b`, in order.
///
/// Upstream: `pocket_fit.zig:215  pub fn dotBf16`.
pub fn dot_bf16(a: &[f32], b: &[u16]) -> f32 {
    let mut s: f32 = 0.0;
    for (x, y) in a.iter().zip(b) {
        s += x * bf(*y);
    }
    s
}

/// b's norm for bf16 `b`.
///
/// Upstream: `pocket_fit.zig:221  pub fn normBf16`.
pub fn norm_bf16(b: &[u16]) -> f32 {
    let mut s: f32 = 0.0;
    for y in b {
        let f = bf(*y);
        s += f * f;
    }
    s.sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A deterministic stand-in for Zig's seeded PRNG: a uniform generator
    /// and a Box-Muller normal, which the walk only uses for spread.
    struct Rng(u64);

    impl Rng {
        fn float(&mut self) -> f32 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((self.0 >> 40) as f32) / (1u64 << 24) as f32
        }

        fn normal(&mut self) -> f32 {
            let u1 = self.float().max(f32::MIN_POSITIVE);
            let u2 = self.float();
            (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
        }
    }

    /// Upstream: `pocket_fit.zig:230  test "a neuron fires on its fact's rows
    /// and stays at zero on the rest; fitted again, it goes quiet on a new
    /// fact's"`.
    #[test]
    fn the_neuron_fires_on_its_facts_rows_and_refits_quiet() {
        let d = 64;
        let mut rng = Rng(9);
        let mut common = vec![0f32; d];
        let mut fact_dir = vec![0f32; d];
        let mut new_dir = vec![0f32; d];
        for k in 0..d {
            common[k] = 1.0 + rng.normal() * 0.1;
            fact_dir[k] = rng.normal();
            new_dir[k] = rng.normal();
        }
        let n_fact = 12;
        let n_rest = 200;
        let n_new = 12;
        let mut rows = vec![0u16; (n_fact + n_rest + n_new) * d];
        for i in 0..n_fact + n_rest + n_new {
            let lean: Option<&[f32]> = if i < n_fact {
                Some(&fact_dir)
            } else if i >= n_fact + n_rest {
                Some(&new_dir)
            } else {
                None
            };
            for k in 0..d {
                let mut val = common[k] + rng.normal() * 0.5;
                if let Some(dir) = lean {
                    val += 1.5 * dir[k];
                }
                rows[i * d + k] = (val.to_bits() >> 16) as u16;
            }
        }
        let xs: Vec<&[u16]> = (0..n_fact + n_rest).map(|i| &rows[i * d..][..d]).collect();
        let kinds: Vec<Kind> = (0..n_fact + n_rest)
            .map(|i| if i < n_fact { Kind::Fact } else { Kind::Other })
            .collect();
        let mut u = vec![0f32; d];
        let first = fit(&xs, &kinds, d, &mut u, FitSettings::default());
        assert_eq!(first.fact_on, 1.0);
        assert_eq!(first.fires, 0);

        // the new fact's rows, which nothing told it about, are where it is
        // fitted again to stay quiet
        let all: Vec<&[u16]> = (0..n_fact + n_rest + n_new)
            .map(|i| &rows[i * d..][..d])
            .collect();
        let kinds2: Vec<Kind> = (0..n_fact + n_rest + n_new)
            .map(|i| {
                if i < n_fact {
                    Kind::Fact
                } else if i < n_fact + n_rest {
                    Kind::Other
                } else {
                    Kind::Steady
                }
            })
            .collect();
        let before = u.clone();
        let again = fit(
            &all,
            &kinds2,
            d,
            &mut u,
            FitSettings {
                warm: true,
                steps: FIT_STEPS / 2,
                fixed: n_fact,
                ..FitSettings::default()
            },
        );
        assert_eq!(again.fact_on, 1.0);
        assert_eq!(again.fires, 0);
        assert!(again.steady_most <= 0.0);
        // its own rows were held fixed: each reads as it did before the refit
        for x in &all[0..n_fact] {
            assert!((dot_bf16(&before, x) - dot_bf16(&u, x)).abs() < 1e-3);
        }
    }

    fn swiglu_family() -> crate::family::Family {
        crate::family::Family {
            neuron: crate::family::Neuron {
                act: crate::family::Activation::Swiglu,
                gated: true,
                margin: 0.5,
                sharp: 16.0,
            },
            quant: crate::family::Quant { bits: 4, group: 32 },
            names: crate::family::Names {
                inputs: &["gate_proj", "up_proj"],
                ..crate::family::Family::default().names
            },
            ..crate::family::Family::default()
        }
    }

    fn geglu_family() -> crate::family::Family {
        crate::family::Family {
            neuron: crate::family::Neuron {
                act: crate::family::Activation::Geglu,
                margin: 0.5,
                sharp: 16.0,
                ..crate::family::Neuron::default()
            },
            quant: crate::family::Quant { bits: 4, group: 32 },
            names: crate::family::Names {
                inputs: &["gate_proj", "up_proj"],
                ..crate::family::Family::default().names
            },
            ..crate::family::Family::default()
        }
    }

    /// Approximate relative equality as Zig's `expectApproxEqRel`.
    fn approx_rel(expected: f32, actual: f32, tol: f32) -> bool {
        let diff = (expected - actual).abs();
        diff <= tol * expected.abs().max(actual.abs()) || diff == 0.0
    }

    /// `x` written and read back as the family stores its experts.
    fn stored(x: &mut [f32], q: crate::family::Quant) {
        let mut w = vec![0u32; crate::affine::words_of(q, x.len())];
        let mut s = vec![0u16; x.len() / q.group];
        let mut b = vec![0u16; x.len() / q.group];
        crate::affine::quantize(q, x, &mut w, &mut s, &mut b);
        crate::affine::dequantize(q, &w, &s, &b, x);
    }

    /// Fit one neuron of family `fam` on 16 fact rows against 300 others,
    /// store both rows, and read it through `gate`.
    fn fits_and_stores(fam: crate::family::Family, gate: fn(f32) -> f32) {
        const D: usize = 128;
        let mut rng = Rng(21);
        let mut common = vec![0f32; D];
        let mut lean = vec![0f32; D];
        for k in 0..D {
            common[k] = 1.0 + rng.normal() * 0.1;
            lean[k] = rng.normal();
        }
        let n_fact = 16;
        let n_rest = 300;
        let mut rows = vec![0u16; (n_fact + n_rest) * D];
        for i in 0..n_fact + n_rest {
            for k in 0..D {
                let mut v = common[k] + rng.normal() * 0.5;
                if i < n_fact {
                    v += 1.5 * lean[k];
                }
                rows[i * D + k] = (v.to_bits() >> 16) as u16;
            }
        }
        let xs: Vec<&[u16]> = (0..n_fact + n_rest).map(|i| &rows[i * D..][..D]).collect();
        let kinds: Vec<Kind> = (0..n_fact + n_rest)
            .map(|i| if i < n_fact { Kind::Fact } else { Kind::Other })
            .collect();
        let mut u = vec![0f32; D];
        let got = fit(
            &xs,
            &kinds,
            D,
            &mut u,
            FitSettings {
                below: fam.neuron.margin,
                ..FitSettings::default()
            },
        );
        assert_eq!(got.fact_on, 1.0);
        assert_eq!(got.fires, 0);
        assert!(got.steady_most.max(got.other_most) <= -fam.neuron.margin + 0.05);
        // as the forward and the shards hold it: gate row sharp u, up row
        // u / sharp, each quantized
        let mut g = vec![0f32; D];
        let mut w = vec![0f32; D];
        crate::neuron::gate_row(fam.neuron.sharp, &u, &mut g);
        crate::neuron::up_row(fam.neuron.sharp, &u, &mut w);
        stored(&mut g, fam.quant);
        stored(&mut w, fam.quant);
        let mut least = f32::INFINITY;
        let mut most: f32 = 0.0;
        for (x, k) in xs.iter().zip(&kinds) {
            let a = gate(dot_bf16(&g, x)) * dot_bf16(&w, x);
            if *k == Kind::Fact {
                least = least.min(a);
                // within a hair of relu(u x)^2 on its own rows, but for the
                // rows' quantization
                let want = crate::neuron::act(
                    crate::neuron::Act::Relu2,
                    fam.neuron.sharp,
                    dot_bf16(&u, x),
                    0.0,
                );
                assert!(approx_rel(want, a, 0.15), "{want} vs {a}");
            } else {
                most = most.max(a.abs());
            }
        }
        assert!(least >= 0.7);
        assert!(most <= 1e-3 * least);
        // the same rows through act(): u x and g x as the pocket reads them
        let x = xs[0];
        let lhs = gate(dot_bf16(&g, x)) * dot_bf16(&w, x);
        let rhs = crate::neuron::act(
            fam.neuron.act.into(),
            fam.neuron.sharp,
            fam.neuron.sharp * dot_bf16(&w, x),
            dot_bf16(&g, x),
        );
        assert!(approx_rel(lhs, rhs, 1e-5), "{lhs} vs {rhs}");
    }

    /// Upstream: `swiglu_test.zig:29  test "a SwiGLU neuron fitted at margin
    /// 0.5 and stored at 4 bits in groups of 32 fires on its rows and stays
    /// near zero elsewhere"`.
    #[test]
    fn a_swiglu_neuron_fitted_and_stored_fires_on_its_rows() {
        fits_and_stores(swiglu_family(), crate::neuron::silu);
    }

    /// Upstream: `swiglu_test.zig:33  test "a GeGLU neuron fitted at margin 0.5
    /// and stored at 4 bits in groups of 32 fires on its rows and stays near
    /// zero elsewhere"`.
    #[test]
    fn a_geglu_neuron_fitted_and_stored_fires_on_its_rows() {
        fits_and_stores(geglu_family(), crate::neuron::gelu);
    }
}