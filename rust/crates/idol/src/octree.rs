//! The octree decoder's host part: the level modulation, systematic
//! resampling, compaction and the leaves' jitter.
//!
//! Port of `zig/src/families/idol/octree.zig` (281 lines). The two Zig
//! `FailingAllocator` tests (descend/root freeing on allocation failure) are
//! left out: safe Rust Vec allocation has no injectable failing-allocator seam.

use crate::decoder_config as dc;

const H: usize = dc::HIDDEN as usize;
const P: usize = dc::CHILDREN;

/// IEEE binary16 bit pattern of `x` (round to nearest even, matching Zig's
/// `@floatCast(f16, f32)`), kept as bits since stable Rust has no `f16` type.
pub(crate) fn f32_to_f16_bits(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let frac = bits & 0x7f_ffff;
    if exp == 0xff {
        if frac == 0 {
            return sign | 0x7c00;
        }
        return sign | 0x7e00 | ((frac >> 13) as u16);
    }
    if exp == 0 {
        return sign;
    }
    let e = exp - 127;
    if e > 15 {
        return sign | 0x7c00;
    }
    if e >= -14 {
        let mant = (frac >> 13) as u16;
        let rem = frac & 0x1fff;
        let mut h = ((e + 15) as u16) << 10 | mant;
        if rem > 0x1000 || (rem == 0x1000 && (h & 1) == 1) {
            h = h.wrapping_add(1);
        }
        return sign | h;
    }
    if e < -25 {
        return sign;
    }
    let sig = frac | 0x80_0000;
    let shift = (-e - 1) as u32;
    let h = sig >> shift;
    let rem = sig & ((1u32 << shift) - 1);
    let half = 1u32 << (shift - 1);
    let mut m = h as u16;
    if rem > half || (rem == half && (m & 1) == 1) {
        m += 1;
    }
    sign | m
}

pub(crate) fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = u32::from(h & 0x8000) << 16;
    let exp = u32::from((h >> 10) & 0x1f);
    let mant = u32::from(h & 0x3ff);
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let v = (mant as f32) * (2.0f32).powi(-24);
        return if sign != 0 { -v } else { v };
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7f80_0000 | (mant << 13));
    }
    f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
}

pub(crate) fn half(x: f32) -> f32 {
    f16_bits_to_f32(f32_to_f16_bits(x))
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// torch.linspace(start, end, n) in fp32 as its CPU kernel computes it: fma
/// from the nearer end.
///
/// Upstream: `octree.zig:17  pub fn linspace`.
pub fn linspace(out: &mut [f32], start: f32, end: f32) {
    let n = out.len();
    let step = (end - start) / (n - 1) as f32;
    for (i, o) in out.iter_mut().enumerate() {
        *o = if i < n / 2 {
            step.mul_add(i as f32, start)
        } else {
            (-step).mul_add((n - 1 - i) as f32, end)
        };
    }
}

/// Where torch's CPU pow (built at init, not saved: the model's constants)
/// rounds 2^linspace the other way, in ulps.
const TORCH_POW: [(usize, i32); 6] = [(43, -1), (72, -1), (95, -1), (113, 1), (138, -1), (159, 1)];

/// PcdAbsolutePositionEmbedderv2's frequencies torch.pow(2.0, linspace(0, 10,
/// 170)): correctly rounded but six.
///
/// Upstream: `octree.zig:30  pub fn pointFreqs`.
pub fn point_freqs(out: &mut [f32; dc::PE_FREQS as usize]) {
    linspace(out, 0.0, 10.0);
    for f in out.iter_mut() {
        *f = f64::from(*f).exp2() as f32;
    }
    for (i, ulps) in TORCH_POW {
        out[i] = f32::from_bits((out[i].to_bits() as i32).wrapping_add(ulps) as u32);
    }
}

/// The level modulation's parts in block order: shift, 1 + scale, gate for
/// attention, then for the MLP; fp16.
/// fp16 bit patterns (stable Rust has no `f16`).
pub type Mods = [[u16; H]; 6];

/// The fp32 tensors the level embedding reads: l_embedder's MLP, then
/// adaLN_modulation's linear.
pub struct LevelWeights<'a> {
    pub l1: &'a [f32],
    pub l1_b: &'a [f32],
    pub l2: &'a [f32],
    pub l2_b: &'a [f32],
    pub ada: &'a [f32],
    pub ada_b: &'a [f32],
}

/// y[o] = sum over k of x[k] w[o, k] + b[o] in fp32, w stored (outputs,
/// inputs).
fn project(w: &[f32], b: &[f32], x: &[f32], y: &mut [f32]) {
    assert!(w.len() == x.len() * y.len() && b.len() == y.len());
    for (row, o) in y.iter_mut().enumerate() {
        let ws = &w[row * x.len()..][..x.len()];
        let mut sum = 0.0f32;
        for k in 0..x.len() {
            sum += ws[k] * x[k];
        }
        *o = sum + b[row];
    }
}

/// adaLN_modulation(l_embedder(2^level)) as fp16, the two scales as
/// fp16(1 + scale), as the blocks read them.
///
/// Upstream: `octree.zig:45  pub fn levelMods`.
pub fn level_mods(w: &LevelWeights<'_>, level: u8, out: &mut Mods) {
    let hf = dc::LEVEL_FREQS / 2;
    let t: f32 = (1u32 << level) as f32;
    let lg: f32 = -(f64::from(dc::LEVEL_PERIOD)).ln() as f32;
    let mut freq = [0.0f32; dc::LEVEL_FREQS];
    for i in 0..hf {
        let e: f32 = lg * i as f32 / hf as f32;
        let a = ((t * (f64::from(e).exp() as f32)) * 2.0) * std::f32::consts::PI;
        freq[i] = a.cos();
        freq[hf + i] = a.sin();
    }
    let mut mid = [0.0f32; H];
    project(w.l1, w.l1_b, &freq, &mut mid);
    for v in &mut mid {
        *v = silu(*v);
    }
    let mut emb = [0.0f32; H];
    project(w.l2, w.l2_b, &mid, &mut emb);
    for v in &mut emb {
        *v = silu(*v);
    }
    let mut md = [0.0f32; 6 * H];
    project(w.ada, w.ada_b, &emb, &mut md);
    for (i, v) in md.iter().enumerate() {
        let part = i / H;
        let value = if part == 1 || part == 4 {
            half(1.0 + half(*v))
        } else {
            *v
        };
        out[part][i % H] = f32_to_f16_bits(value);
    }
}

/// The parents' cell centres in [0, 1]: (coords + 0.5) / 2^(level - 1), fp32
/// [rows, 3].
///
/// Upstream: `octree.zig:68  pub fn centres`.
pub fn centres(coords: &[[u32; 3]], level: u8, out: &mut [f32]) {
    let res: f32 = (1u32 << (level - 1)) as f32;
    for (c, r) in coords.iter().zip(0..) {
        for a in 0..3 {
            out[r * 3 + a] = (c[a] as f32 + 0.5) / res;
        }
    }
}

/// softmax over each row of 8 logits, in place.
///
/// Upstream: `octree.zig:77  pub fn softmax`.
pub fn softmax(rows: &mut [f32]) {
    let mut r: usize = 0;
    while r < rows.len() {
        r += P;
        let x = &mut rows[r - P..r];
        let mut top = x[0];
        for &v in &x[1..] {
            top = top.max(v);
        }
        let mut sum = 0.0f32;
        for v in x.iter_mut() {
            *v = (*v - top).exp();
            sum += *v;
        }
        for v in x.iter_mut() {
            *v /= sum;
        }
    }
}

/// A reference run's draws: each level's parents and their draws (NaN where
/// torch drew none), and the jitter.
///
/// Upstream: `octree.zig:112  pub const Replay`.
pub struct Replay {
    pub parents: Vec<Vec<[u32; 3]>>,
    pub draws: Vec<Vec<f32>>,
    pub jitter: Vec<f32>,
}

impl Replay {
    /// The reference's draw for the parent at `coord`: by row when the rows
    /// agree, else by searching its parents.
    #[must_use]
    pub fn draw(&self, level: u8, coord: [u32; 3], row: usize) -> f32 {
        let ps = &self.parents[level as usize - 1];
        if row < ps.len() && ps[row] == coord {
            return self.draws[level as usize - 1][row];
        }
        for (p, i) in ps.iter().zip(0..) {
            if *p == coord {
                return self.draws[level as usize - 1][i];
            }
        }
        f32::NAN
    }
}

/// Where systematic_sample's uniform draws come from: replayed from a
/// reference run, or a generator.
///
/// Upstream: `octree.zig:93  pub const Draws`.
pub enum Draws<'a> {
    Native(u64),
    Replay(&'a Replay),
}

fn native_next(state: &mut u64) -> f32 {
    // splitmix64 in place of Zig's DefaultPrng (Xoshiro256++): uniform f32 in
    // [0, 1) from the top 24 bits.
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut x = *state;
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^= x >> 31;
    ((x >> 40) as f32) / ((1u32 << 24) as f32)
}

impl Draws<'_> {
    /// The draw for the row of parent `coord` at `level`, `row` in the level's
    /// order.
    pub fn draw(&mut self, level: u8, coord: [u32; 3], row: usize) -> f32 {
        match self {
            Draws::Native(state) => native_next(state),
            Draws::Replay(r) => r.draw(level, coord, row),
        }
    }

    /// The leaves' jitter value `i` (point i / 3, axis i % 3).
    pub fn jitter(&mut self, i: usize) -> f32 {
        match self {
            Draws::Native(state) => native_next(state),
            Draws::Replay(r) => r.jitter.get(i).copied().unwrap_or(f32::NAN),
        }
    }
}

/// systematic_sample for one parent: `n` points among 8 children by
/// probabilities `p` and offset draw `u`.
///
/// Upstream: `octree.zig:128  pub fn split`.
pub fn split(p: &[f32; P], n: u32, u: f32, out: &mut [u32; P]) {
    *out = [0; P];
    if n == 0 {
        return;
    }
    let mut q = [0.0f32; P];
    let mut sum = 0.0f32;
    for (o, &v) in q.iter_mut().zip(p.iter()) {
        *o = v.max(0.0);
        sum += *o;
    }
    let by = sum.max(1.0);
    for v in &mut q {
        *v = if sum == 0.0 { 1.0 / P as f32 } else { *v / by };
    }
    // cdf clamped to fp32's 1 - 1e-12, which is 1
    let mut cdf = [0.0f32; P];
    let mut acc = 0.0f32;
    for (c, &v) in cdf.iter_mut().zip(q.iter()) {
        acc += v;
        *c = acc.min(1.0);
    }
    let nf = n as f32;
    let first = u / nf;
    for j in 0..n {
        let us = (first + j as f32 / nf).min(1.0);
        let mut idx: usize = 0;
        while idx < P && cdf[idx] < us {
            idx += 1;
        }
        out[idx.min(P - 1)] += 1;
    }
}

/// One octree level: the parents' counts split by `probs` [rows, 8]; the
/// children that got points, in order.
///
/// Upstream: `octree.zig:159  pub const Level`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Level {
    pub coords: Vec<[u32; 3]>,
    pub counts: Vec<u32>,
}

/// Upstream: `octree.zig:164  pub fn root`.
#[must_use]
pub fn root(points: usize) -> Level {
    Level {
        coords: vec![[0, 0, 0]],
        counts: vec![points as u32],
    }
}

/// The 8 children of every parent, split by probs and draws, kept where they
/// got points (parent-major, i + 2j + 4k).
///
/// Upstream: `octree.zig:172  pub fn descend`.
pub fn descend(
    parents: &Level,
    probs: &[f32],
    level: u8,
    draws: &mut Draws<'_>,
    mut splits: Option<&mut [u32]>,
) -> Level {
    assert!(probs.len() == parents.coords.len() * P);
    let mut coords: Vec<[u32; 3]> = Vec::new();
    let mut counts: Vec<u32> = Vec::new();
    for (r, (&c, &n)) in parents.coords.iter().zip(parents.counts.iter()).enumerate() {
        let mut got = [0u32; P];
        let u = if n == 0 {
            0.0
        } else {
            draws.draw(level, c, r)
        };
        let mut p = [0.0f32; P];
        p.copy_from_slice(&probs[r * P..][..P]);
        split(&p, n, u, &mut got);
        if let Some(s) = splits.as_deref_mut() {
            s[r * P..][..P].copy_from_slice(&got);
        }
        for (i, &m) in got.iter().enumerate() {
            if m == 0 {
                continue;
            }
            let o = [i as u32 & 1, (i as u32 >> 1) & 1, (i as u32) >> 2];
            coords.push([c[0] * 2 + o[0], c[1] * 2 + o[1], c[2] * 2 + o[2]]);
            counts.push(m);
        }
    }
    Level { coords, counts }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AnchorError {
    AnchorCount,
    MissingDraw,
}

/// The anchors: each leaf repeated by its count, (coords + jitter) / 2^level,
/// fp32 [points, 3].
///
/// Upstream: `octree.zig:196  pub fn anchors`.
///
/// # Errors
/// [`AnchorError::AnchorCount`] or [`AnchorError::MissingDraw`].
pub fn anchors(
    leaves: &Level,
    level: u8,
    draws: &mut Draws<'_>,
    out: &mut [f32],
) -> Result<(), AnchorError> {
    let mut at: usize = 0;
    let res: f32 = (1u32 << level) as f32;
    for (&c, &n) in leaves.coords.iter().zip(leaves.counts.iter()) {
        for _ in 0..n {
            if at + 3 > out.len() {
                return Err(AnchorError::AnchorCount);
            }
            for a in 0..3 {
                let j = draws.jitter(at + a);
                if j.is_nan() {
                    return Err(AnchorError::MissingDraw);
                }
                out[at + a] = (c[a] as f32 + j) / res;
            }
            at += 3;
        }
    }
    if at != out.len() {
        return Err(AnchorError::AnchorCount);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors octree.zig:227: linspace takes each value from its nearer end
    /// with an fma, as torch's CPU kernel.
    #[test]
    fn linspace_takes_each_value_from_its_nearer_end_with_an_fma_as_torchs_cpu_kernel() {
        let mut v = [0.0f32; 7];
        linspace(&mut v, 0.0, 1.0);
        assert_eq!(0.0, v[0]);
        assert_eq!(1.0, v[6]);
        let mut f = [0.0f32; dc::PE_FREQS as usize];
        point_freqs(&mut f);
        assert_eq!(1.0, f[0]);
        assert_eq!(1024.0, f[dc::PE_FREQS as usize - 1]);
        let mut l = [0.0f32; dc::PE_FREQS as usize];
        linspace(&mut l, 0.0, 10.0);
        assert_eq!(f32::from_bits(0x3d72_5deb), l[1]);
    }

    /// Mirrors octree.zig:244: systematic resampling keeps the count and
    /// follows the cdf.
    #[test]
    fn systematic_resampling_keeps_the_count_and_follows_the_cdf() {
        let mut out = [0u32; P];
        let p = [0.5f32, 0.0, 0.25, 0.0, 0.0, 0.0, 0.0, 0.25];
        split(&p, 8, 0.5, &mut out);
        assert_eq!([4, 0, 2, 0, 0, 0, 0, 2], out);
        split(&p, 1, 0.6, &mut out);
        assert_eq!([0, 0, 1, 0, 0, 0, 0, 0], out);
        split(&[0.0; P], 8, 0.5, &mut out);
        assert_eq!([1; P], out);
        split(&[0.0; P], 8, 0.0, &mut out);
        assert_eq!([2, 1, 1, 1, 1, 1, 1, 0], out);
        let low = [0.25f32, 0.25, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        split(&low, 4, 0.5, &mut out);
        assert_eq!([1, 1, 0, 0, 0, 0, 0, 2], out);
    }

    /// Mirrors octree.zig:264: descend packs children parent-major in
    /// i + 2j + 4k order; anchors land inside their leaves.
    #[test]
    fn descend_packs_children_parent_major_and_anchors_land_inside_their_leaves() {
        let parents = Level {
            coords: vec![[0, 0, 0], [1, 0, 1]],
            counts: vec![2, 1],
        };
        let mut probs = [0.0f32; 2 * P];
        probs[3] = 1.0;
        probs[P + 4] = 1.0;
        let mut d = Draws::Native(1);
        let next = descend(&parents, &probs, 2, &mut d, None);
        assert_eq!(&[2, 1], next.counts.as_slice());
        assert_eq!([1, 1, 0], next.coords[0]);
        assert_eq!([2, 0, 3], next.coords[1]);
        let mut pts = [0.0f32; 9];
        anchors(&next, 2, &mut d, &mut pts).unwrap();
        for p in 0..3 {
            for ax in 0..3 {
                let c = next.coords[if p < 2 { 0 } else { 1 }][ax] as f32;
                assert!(pts[p * 3 + ax] >= c / 4.0 && pts[p * 3 + ax] < (c + 1.0) / 4.0);
            }
        }
    }
}
