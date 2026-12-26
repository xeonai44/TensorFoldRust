//! DFlash2's path selector on rank 0: each draft among a row's 16 likeliest
//! by the previous draft's codebook row.
//!
//! Port of `zig/src/families/glm/dflash_select.zig` (194 lines) with both
//! upstream tests mirrored. All host work (candidate filtering, codebook
//! scoring, softmax chances, Gumbel-keyed draws) is here; the CUDA gather
//! and block pass that fill `cand` and `gh` ride the device tape.

use tensorfold_lanes::gpu_full;

use crate::dflash::{Drafter, BLOCK, CW, RANK, TOPK, VOCAB};
#[cfg(test)]
use crate::dflash::Knobs;

/// The sampler's own floor on a temperature (`dflash_draw.zig:13`).
pub const TEMPERATURE_FLOOR: f64 = 1e-6;

/// A sampled stream's pick: its seed, the temperature it samples at and
/// the noise weight (`dflash_draw.zig:64  Keyed`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Keyed {
    pub seed: u64,
    pub temp: f64,
    pub weight: f64,
}

impl Keyed {
    /// Null (the greedy pick, no draw) unless the stream samples at a
    /// temperature above 0 and the weight is above 0
    /// (`dflash_draw.zig:70  pub fn of`).
    #[must_use]
    pub fn of(sampling: Option<tensorfold_lanes::sampling::Sampling>, weight: f64) -> Option<Keyed> {
        let s = sampling?;
        if s.temperature.is_nan() || s.temperature <= 0.0 || weight.is_nan() || weight <= 0.0 {
            return None;
        }
        Some(Keyed {
            seed: s.seed,
            temp: s.temperature.max(TEMPERATURE_FLOOR),
            weight,
        })
    }

    /// The Gumbel draw -ln(-ln(u)) of the sampler's clamped keyed uniform
    /// for token `id` at `position` (`dflash_draw.zig:78  pub fn gumbel`).
    #[must_use]
    pub fn gumbel(self, position: u32, id: u32) -> f64 {
        let u = f64::from(gpu_full::race_uniform(self.seed, position, id));
        -(-u.ln()).ln()
    }
}

/// The position block row `t` (1 to 7) will occupy: `pos` is the cache
/// length, so the first draft lands at pos + 1
/// (`dflash_draw.zig:83  pub fn draftPosition`).
#[must_use]
pub fn draft_position(pos: i64, t: usize) -> u32 {
    (pos + t as i64) as u32
}

/// The chain rule: the first draft is held; a later one whose product is
/// under `cut` is dropped, ending the chain (`dflash_draw.zig:88  pub fn holdChain`).
pub fn hold_chain(chances: &mut [f64], cut: f64) {
    let mut chain: f64 = 1.0;
    for (j, c) in chances.iter_mut().enumerate() {
        chain *= *c;
        if j > 0 && chain < cut {
            *c = 0.0;
        }
        if *c == 0.0 {
            chain = 0.0;
        }
    }
}

/// One row's candidate: a logit and a vocabulary id.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Cand {
    pub v: f32,
    pub id: u32,
}

/// One stream's request (`dflash.zig:89  pub const Req`'s selector fields).
pub struct Req<'a> {
    pub slot: u32,
    pub pos: i64,
    pub n: usize,
    pub anchor: u32,
    pub propose: bool,
    pub out: Option<&'a mut [u32]>,
    pub probs: Option<&'a mut [f64]>,
    pub sampling: Option<tensorfold_lanes::sampling::Sampling>,
}

fn bf(x: u16) -> f32 {
    f32::from_bits(u32::from(x) << 16)
}

/// Stream `i`'s 7 drafts: each row's best of the ranks' 16 by logit plus
/// codebook score; keyed to the draw if sampled.
///
/// Upstream: `dflash_select.zig:14  pub fn select`.
#[allow(clippy::too_many_arguments)]
pub fn select(dr: &Drafter, i: usize, m: usize, q: Req<'_>) {
    let Req {
        slot: _,
        pos,
        n: _,
        anchor,
        propose: _,
        out,
        probs,
        sampling,
    } = q;
    let out = out.expect("select needs an output slice");
    let mut probs = probs;
    // Clamp an out-of-vocab anchor so codebook lookup and empty-row
    // fallback stay in bounds.
    let mut prev: usize = if anchor < VOCAB as u32 { anchor as usize } else { 0 };
    let keyed = Keyed::of(sampling, dr.knobs.noise);
    for t in 1..BLOCK {
        let r = i * BLOCK + t;
        let mut c: [Cand; TOPK] = [Cand { v: 0.0, id: 0 }; TOPK];
        let mut n: usize = 0;
        for rk in 0..dr.world {
            let blk = &dr.cand[rk * m * CW + r * CW..][..CW];
            for j in 0..TOPK {
                // df_top16 emits 0x7fffffff when a row has no winner; skip
                // any id outside the codebook.
                if blk[j] < 0 || blk[j] >= VOCAB as i32 {
                    continue;
                }
                let cand = Cand {
                    v: f32::from_bits(blk[TOPK + j] as u32),
                    id: blk[j] as u32,
                };
                if n < TOPK {
                    c[n] = cand;
                    n += 1;
                    continue;
                }
                let mut lo: usize = 0;
                for m2 in 1..TOPK {
                    if c[m2].v < c[lo].v {
                        lo = m2;
                    }
                }
                if cand.v > c[lo].v {
                    c[lo] = cand;
                }
            }
        }
        if n == 0 {
            // no candidate (cannot happen with a whole vocabulary): the
            // anchor repeated, chance 0
            for k in (t - 1)..(BLOCK - 1) {
                out[k] = prev as u32;
                if let Some(p) = probs.as_deref_mut() {
                    p[k] = 0.0;
                }
            }
            return;
        }
        let g = &dr.gh[r * RANK..][..RANK];
        let p_row = &dr.pred[prev * RANK..][..RANK];
        let mut pg = [0f32; RANK];
        for (o, (&p, &x)) in pg.iter_mut().zip(p_row.iter().zip(g)) {
            *o = bf(p) * x;
        }
        let mut best: usize = 0;
        let mut sc = [0f32; TOPK];
        for (m2, cand) in c[..n].iter().enumerate() {
            let s_row = &dr.succ[cand.id as usize * RANK..][..RANK];
            let mut dot: f32 = 0.0;
            for (&a, &b) in pg.iter().zip(s_row) {
                dot += a * bf(b);
            }
            sc[m2] = (f64::from(cand.v) + dr.knobs.edge * f64::from(dot)) as f32;
            if keyed.is_none() && sc[m2] > sc[best] {
                best = m2;
            }
        }
        let temp = dr.knobs.beta.unwrap_or(dr.temp);
        let mut z: f64 = 0.0;
        if let Some(k) = keyed {
            let pos = draft_position(pos, t);
            let mut cs = [0f64; TOPK]; // the chance scores, on the stream's temperature
            let mut top: f64 = 0.0;
            for m2 in 0..n {
                let draw_g = k.gumbel(pos, c[m2].id);
                let scaled = f64::from(sc[m2]) / k.temp;
                let key = scaled + k.weight * draw_g;
                cs[m2] = if dr.knobs.beta.is_some() {
                    scaled + draw_g
                } else {
                    scaled
                };
                if m2 == 0 || key > top {
                    top = key;
                    best = m2;
                }
            }
            for &x in &cs[..n] {
                z += ((x - cs[best]) / temp).exp();
            }
        } else {
            for m2 in 0..n {
                z += ((f64::from(sc[m2]) - f64::from(sc[best])) / temp).exp();
            }
        }
        out[t - 1] = c[best].id;
        if let Some(p) = probs.as_deref_mut() {
            p[t - 1] = 1.0 / z;
        }
        prev = c[best].id as usize;
    }
}

/// A test drafter with the selector's host tables.
#[cfg(test)]
fn test_drafter(world: usize, cand: Vec<i32>, gh: Vec<f32>, book: Vec<u16>) -> Drafter {
    Drafter {
        world,
        temp: 1.0,
        knobs: Knobs::default(),
        cand,
        gh,
        pred: book.clone(),
        succ: book,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn glm_embedding_dflash_selector_skips_sentinel_and_out_of_vocab_candidate_ids() {
        // upstream dflash_select.zig:88
        let world: usize = 2;
        let m: usize = BLOCK;
        let book = vec![0u16; VOCAB * RANK];
        let gh = vec![0f32; m * RANK];
        let mut cand = vec![0i32; world * m * CW];
        let neg_inf = f32::NEG_INFINITY.to_bits() as i32;
        for rk in 0..world {
            for r in 0..m {
                let blk = &mut cand[rk * m * CW + r * CW..][..CW];
                blk[..TOPK].fill(0x7fff_ffff);
                blk[TOPK..CW].fill(neg_inf);
            }
        }
        // Row 1: rank 0 holds only out-of-range IDs (0x7fffffff, VOCAB, -1);
        // rank 1 holds the max valid ID.
        {
            let row1_r0 = &mut cand[CW..][..CW];
            row1_r0[0] = 0x7fff_ffff;
            row1_r0[TOPK] = 10.0f32.to_bits() as i32;
            row1_r0[1] = VOCAB as i32;
            row1_r0[TOPK + 1] = 9.0f32.to_bits() as i32;
            row1_r0[2] = -1;
            row1_r0[TOPK + 2] = 8.0f32.to_bits() as i32;
        }
        {
            let row1_r1 = &mut cand[m * CW + CW..][..CW];
            row1_r1[0] = (VOCAB - 1) as i32;
            row1_r1[TOPK] = 1.5f32.to_bits() as i32;
        }
        let dr = test_drafter(world, cand, gh, book);
        let mut out = [0u32; BLOCK - 1];
        let mut probs = [0f64; BLOCK - 1];
        select(
            &dr,
            0,
            m,
            Req {
                slot: 0,
                pos: 0,
                n: 0,
                anchor: 5,
                propose: true,
                out: Some(&mut out),
                probs: Some(&mut probs),
                sampling: None,
            },
        );
        assert_eq!((VOCAB - 1) as u32, out[0]);
        assert!((probs[0] - 1.0).abs() < 1e-12);
        for k in 1..BLOCK - 1 {
            assert_eq!((VOCAB - 1) as u32, out[k]);
            assert_eq!(0.0, probs[k]);
        }
    }

    #[test]
    fn glm_embedding_dflash_selector_clamps_out_of_vocab_anchor_before_codebook_lookup() {
        // upstream dflash_select.zig:137
        let m: usize = BLOCK;
        let mut book = vec![0u16; VOCAB * RANK];
        // pred[0][0] = 1.0, pred[VOCAB-1][0] = -1.0, succ[2][0] = 4.0,
        // gh[1][0] = 1.0 to separate clamped vs valid anchors.
        book[0] = 0x3f80;
        book[(VOCAB - 1) * RANK] = 0xbf80;
        book[2 * RANK] = 0x4080;
        let mut gh = vec![0f32; m * RANK];
        gh[RANK] = 1.0;
        let mut cand = vec![0i32; m * CW];
        let neg_inf = f32::NEG_INFINITY.to_bits() as i32;
        for r in 0..m {
            let blk = &mut cand[r * CW..][..CW];
            blk[..TOPK].fill(0x7fff_ffff);
            blk[TOPK..CW].fill(neg_inf);
        }
        let dr = test_drafter(1, cand.clone(), gh.clone(), book.clone());
        let mut out = [0u32; BLOCK - 1];
        let mut probs = [0f64; BLOCK - 1];
        // Empty rows with an out-of-vocab anchor fall back to in-vocab
        // token 0 at chance 0.
        for bad_anchor in [VOCAB as u32, 0x7fff_ffff] {
            select(
                &dr,
                0,
                m,
                Req {
                    slot: 0,
                    pos: 0,
                    n: 0,
                    anchor: bad_anchor,
                    propose: true,
                    out: Some(&mut out),
                    probs: Some(&mut probs),
                    sampling: None,
                },
            );
            for (&tok, &pr) in out.iter().zip(probs.iter()) {
                assert_eq!(0, tok);
                assert_eq!(0.0, pr);
            }
        }
        // Valid row-1 candidates with an out-of-vocab anchor use pred[0];
        // the greatest valid anchor keeps pred[VOCAB - 1].
        cand[CW] = 1;
        cand[CW + TOPK] = 2.0f32.to_bits() as i32;
        cand[CW + 1] = 2;
        cand[CW + TOPK + 1] = 1.0f32.to_bits() as i32;
        let dr = test_drafter(1, cand, gh, book);
        select(
            &dr,
            0,
            m,
            Req {
                slot: 0,
                pos: 0,
                n: 0,
                anchor: (VOCAB - 1) as u32,
                propose: true,
                out: Some(&mut out),
                probs: Some(&mut probs),
                sampling: None,
            },
        );
        assert_eq!(1, out[0]);
        for bad_anchor in [VOCAB as u32, 0x7fff_ffff] {
            select(
                &dr,
                0,
                m,
                Req {
                    slot: 0,
                    pos: 0,
                    n: 0,
                    anchor: bad_anchor,
                    propose: true,
                    out: Some(&mut out),
                    probs: Some(&mut probs),
                    sampling: None,
                },
            );
            assert_eq!(2, out[0]);
            assert!(probs[0] > 0.5);
            for k in 1..BLOCK - 1 {
                assert_eq!(2, out[k]);
                assert_eq!(0.0, probs[k]);
            }
        }
    }

    #[test]
    fn host_draw_helpers_pin_the_chain_rule_and_keyed_floor() {
        // port-added: pins Keyed/of/holdChain/draftPosition.
        assert_eq!(None, Keyed::of(None, 1.0));
        let s = tensorfold_lanes::sampling::Sampling {
            seed: 7,
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
        };
        assert_eq!(None, Keyed::of(Some(s), 1.0));
        let s = tensorfold_lanes::sampling::Sampling {
            temperature: 1e-9,
            ..s
        };
        assert_eq!(1e-6, Keyed::of(Some(s), 1.0).unwrap().temp);
        assert_eq!(3, draft_position(0, 3));
        let mut c = [0.9, 0.5, 0.5];
        hold_chain(&mut c, 0.6);
        assert_eq!(0.9, c[0]);
        assert_eq!(0.0, c[1]);
        assert_eq!(0.0, c[2]);
    }
}
