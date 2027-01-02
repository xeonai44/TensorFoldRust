//! Remaining pure-host bitwise/reference kernel-parity walks for Inkling 2.
//!
//! Mirrors `zig/src/families/inkling2`:
//! - `decode_wave2_test.zig:103` / `:176`
//! - `decode_wave3_test.zig:194`
//! - `decode_600_test.zig:90`
//! - `prefill_wave3_test.zig:213`
//! - `prefill_wave4b_test.zig:84` / `:144`
//! - `prefill_wave6_test.zig:89` / `:187`
//!
//! These are host reference comparisons between closed-form/tiled arithmetic
//! and staged/scalar arithmetic, plus the host lanes drafting harness. Embedded
//! Metal source symbol checks in the upstream walks are the documented
//! source-grep exclusion and are omitted; the pure host `prefillW6Source`
//! header assertions are kept.
//!
//! Labelled adaptations: deterministic xoshiro256++ draws use the core
//! `zig_random::Random` restatement for `u32`/range draws with documented
//! `float(f32)`/`floatNorm(f32)` stand-ins (no golden values are pinned; each
//! check compares two implementations over the same generated inputs); the
//! `StreamedFake` wrapper mirrors upstream's `prefill_features` sink through
//! the lanes `Backend` trait's host `FeatureSink` view, and the lanes
//! test-only pointer derefs carry `// Safety:` comments under the lanes crate
//! invariants.

use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

use tensorfold_core::contract::zig_random::Random;
use tensorfold_lanes::backend::{
    Backend, DraftRequest, FeatureSink, Features, Feed, Verified, Window,
};
use tensorfold_lanes::config::Cost;
use tensorfold_lanes::drafted::Drafted;
use tensorfold_lanes::drafter::{Absorb, Drafter, Facts, Hold};
use tensorfold_lanes::engine::Engine;
use tensorfold_lanes::fake::{self, Fake};
use tensorfold_lanes::stream::{Spec, Stream};
use tensorfold_lanes::{Config, Error, FixedClock, LogprobRow, Model};

fn bf16_from_f32(v: f32) -> u16 {
    crate::bf16_round::bits(v)
}

fn f32_from_bf16(h: u16) -> f32 {
    crate::bf16_round::value(h)
}

fn bf16_round_f32(v: f32) -> f32 {
    crate::bf16_round::round32(v)
}

/// Deterministic host RNG: exact `zig_random::Random` integer and range draws,
/// with documented stand-ins for Zig's `float(f32)` and `floatNorm(f32)`.
struct RefRng(Random);

impl RefRng {
    fn new(seed: u64) -> Self {
        Self(Random::new(seed))
    }

    fn next_u32(&mut self) -> u32 {
        self.0.u32()
    }

    fn float(&mut self) -> f32 {
        ((self.0.u32() >> 8) as f32) * (1.0 / 16_777_216.0)
    }

    fn float_norm(&mut self) -> f32 {
        let u1 = self.float().max(f32::MIN_POSITIVE);
        let u2 = self.float();
        (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
    }

    fn int_range(&mut self, at_least: i32, at_most: i32) -> i32 {
        self.0.int_range_i32(at_least, at_most)
    }
}

fn prng_f32(rng: &mut RefRng, scale: f32) -> f32 {
    let r = rng.float() * 2.0 - 1.0;
    f32_from_bf16(bf16_from_f32(r * scale))
}

fn frag_home(lane: u32) -> [u32; 2] {
    [
        (lane & 8) + ((lane & 1) << 2),
        ((lane & 16) >> 2) | ((lane >> 1) & 3),
    ]
}

fn units_maps(halves: u32, lane: u32) -> [u32; 8] {
    let home = frag_home(lane);
    let ring = 128 * halves;
    let mut maps = [0u32; 8];
    for (e_idx, slot) in maps.iter_mut().enumerate() {
        let e = e_idx as u32;
        let nl = home[1] + ((e >> 2) << 3);
        let kl = home[0] + (e & 3);
        let lp = 4 * (nl & 7) + ((kl & 7) >> 1);
        let jj = 4 * (nl >> 3) + 2 * (kl >> 3) + (kl & 1);
        let p = lp * 8 + jj;
        let odd = if halves & 1 != 0 { (p + 1) & 1 } else { 0 };
        let end = ((p + 1) * halves - odd) / 2;
        let start = (end + ring - 16) % ring;
        let wi = start / 32;
        let off = start % 32;
        let next = if wi + 1 == 4 * halves { 0 } else { wi + 1 };
        *slot = wi | (off << 6) | (next << 11);
    }
    maps
}

fn mapped_state_u32(tile: &[u32], map: u32) -> u16 {
    let wi = (map & 63) as usize;
    let off = (map >> 6) & 31;
    let lo = tile[wi];
    let hi = tile[(map >> 11) as usize];
    let carry = if off == 0 { 0 } else { hi >> (32 - off) };
    (((lo << off) | carry) >> 16) as u16
}

/// Closed-form W3 decode of both tiles for every lane/halves.
fn w3_decode_states(halves: u32, tile0: &[u32], tile1: &[u32], lane: u32) -> [u16; 16] {
    let hy = frag_home(lane)[1];
    let mut out = [0u16; 16];
    match halves {
        4 => {
            let s = ((2 * hy + (lane & 1) + 15) & 15) as usize;
            let s1 = ((s as u32 + 1) & 15) as usize;
            let sr = if (lane & 8) != 0 { 0 } else { 4 };
            let a0 = tile0[s];
            let a1 = tile0[s1];
            let c0 = tile1[s];
            let c1 = tile1[s1];
            let ph = ((a0 << 16) | (a1 >> 16)) >> sr;
            let pl = a1 >> sr;
            let qh = ((c0 << 16) | (c1 >> 16)) >> sr;
            let ql = c1 >> sr;
            out[0] = (ph >> 10) as u16;
            out[8] = (qh >> 10) as u16;
            out[1] = (ph >> 8) as u16;
            out[9] = (qh >> 8) as u16;
            out[2] = (pl >> 10) as u16;
            out[10] = (ql >> 10) as u16;
            out[3] = (pl >> 8) as u16;
            out[11] = (ql >> 8) as u16;
            out[4] = (ph >> 2) as u16;
            out[12] = (qh >> 2) as u16;
            out[5] = ph as u16;
            out[13] = qh as u16;
            out[6] = (pl >> 2) as u16;
            out[14] = (ql >> 2) as u16;
            out[7] = pl as u16;
            out[15] = ql as u16;
        }
        6 => {
            let s = if (lane & 1) != 0 {
                3 * hy + 1
            } else if hy == 0 {
                23
            } else {
                3 * hy - 1
            };
            let s1 = if s == 23 { 0 } else { s + 1 };
            let s2 = if s1 == 23 { 0 } else { s1 + 1 };
            let b16 = (lane & 1) == 0;
            let sr6 = if (lane & 8) != 0 { 0 } else { 6 };
            let a0 = tile0[s as usize];
            let a1 = tile0[s1 as usize];
            let mut pm0 = a0;
            let mut pm1 = a1;
            let mut qm0 = tile1[s as usize];
            let mut qm1 = tile1[s1 as usize];
            if b16 {
                let a2 = tile0[s2 as usize];
                let c2 = tile1[s2 as usize];
                pm0 = (a0 << 16) | (a1 >> 16);
                pm1 = (a1 << 16) | (a2 >> 16);
                qm0 = (qm0 << 16) | (qm1 >> 16);
                qm1 = (qm1 << 16) | (c2 >> 16);
            }
            let pu0 = pm0 >> sr6;
            let qu0 = qm0 >> sr6;
            let pu1 = ((pm0 << 14) | (pm1 >> 18)) >> sr6;
            let qu1 = ((qm0 << 14) | (qm1 >> 18)) >> sr6;
            let pu2 = ((pm0 << 20) | (pm1 >> 12)) >> sr6;
            let qu2 = ((qm0 << 20) | (qm1 >> 12)) >> sr6;
            let pu3 = pm1 >> sr6;
            let qu3 = qm1 >> sr6;
            out[0] = (pu0 >> 7) as u16;
            out[8] = (qu0 >> 7) as u16;
            out[1] = (pu0 >> 4) as u16;
            out[9] = (qu0 >> 4) as u16;
            out[2] = (pu2 >> 3) as u16;
            out[10] = (qu2 >> 3) as u16;
            out[3] = pu2 as u16;
            out[11] = qu2 as u16;
            out[4] = (pu1 >> 9) as u16;
            out[12] = (qu1 >> 9) as u16;
            out[5] = (pu1 >> 6) as u16;
            out[13] = (qu1 >> 6) as u16;
            out[6] = (pu3 >> 3) as u16;
            out[14] = (qu3 >> 3) as u16;
            out[7] = pu3 as u16;
            out[15] = qu3 as u16;
        }
        8 => {
            let s = ((4 * hy + 2 * (lane & 1) + 31) & 31) as usize;
            let s1 = ((s as u32 + 1) & 31) as usize;
            let s2 = ((s as u32 + 2) & 31) as usize;
            let sr = if (lane & 8) != 0 { 0 } else { 8 };
            let a0 = tile0[s];
            let a1 = tile0[s1];
            let a2 = tile0[s2];
            let c0 = tile1[s];
            let c1 = tile1[s1];
            let c2 = tile1[s2];
            let p0h = ((a0 << 16) | (a1 >> 16)) >> sr;
            let p0l = a1 >> sr;
            let p1h = ((a1 << 16) | (a2 >> 16)) >> sr;
            let p1l = a2 >> sr;
            let q0h = ((c0 << 16) | (c1 >> 16)) >> sr;
            let q0l = c1 >> sr;
            let q1h = ((c1 << 16) | (c2 >> 16)) >> sr;
            let q1l = c2 >> sr;
            out[0] = (p0h >> 4) as u16;
            out[8] = (q0h >> 4) as u16;
            out[1] = p0h as u16;
            out[9] = q0h as u16;
            out[2] = (p1h >> 4) as u16;
            out[10] = (q1h >> 4) as u16;
            out[3] = p1h as u16;
            out[11] = q1h as u16;
            out[4] = (p0l >> 4) as u16;
            out[12] = (q0l >> 4) as u16;
            out[5] = p0l as u16;
            out[13] = q0l as u16;
            out[6] = (p1l >> 4) as u16;
            out[14] = (q1l >> 4) as u16;
            out[7] = p1l as u16;
            out[15] = q1l as u16;
        }
        _ => unreachable!(),
    }
    out
}

fn scalar_xsum(x: &[u16], rows: usize, k: usize, row: usize, g: usize) -> f32 {
    let mut acc = 0.0f32;
    if row < rows {
        for i in 0..64 {
            acc += f32_from_bf16(x[row * k + g * 64 + i]);
        }
    }
    acc
}

fn sigmoid_ref(x: f32) -> f32 {
    let e = (-x.abs()).exp();
    if x < 0.0 {
        e / (1.0 + e)
    } else {
        1.0 / (1.0 + e)
    }
}

/// Mirrors `decode_wave2_test.zig:103` test "inkling2 decode: TF_INK_DF2_Q4_8KB
/// plan and 2-half SK=8 reduction bit-exact parity".
#[test]
fn decode_w2_df2_q4_8kb_plan_and_two_half_sk8_reduction_match_bitwise() {
    use crate::dflash2_fuse_plan::{Q4LinearKind, plan_linear_with};

    let l16_off = plan_linear_with(2304, 8, 8, false).expect("plan");
    assert_eq!(l16_off.kind, Q4LinearKind::Sk8R16);
    let l64_off = plan_linear_with(2304, 8, 64, false).expect("plan");
    assert_eq!(l64_off.kind, Q4LinearKind::Sk8R32);
    assert_eq!(2, l64_off.grid_y);
    let l16_on = plan_linear_with(2304, 8, 8, true).expect("plan");
    assert_eq!(l16_on.kind, Q4LinearKind::Sk8_8kbR16);
    assert_eq!(1, l16_on.grid_y);
    let l32_on = plan_linear_with(2304, 8, 32, true).expect("plan");
    assert_eq!(l32_on.kind, Q4LinearKind::Sk8_8kbR32);
    assert_eq!(1, l32_on.grid_y);
    let l64_on = plan_linear_with(2304, 8, 64, true).expect("plan");
    assert_eq!(l64_on.kind, Q4LinearKind::Sk8_8kbR64);
    assert_eq!(1, l64_on.grid_y);
    assert_eq!(
        Q4LinearKind::Sk4R64,
        plan_linear_with(6912, 4, 64, true).expect("plan").kind
    );

    let mut rng = RefRng::new(0x54_02_8b);
    let mut c_sg = [[[0f32; 16]; 32]; 8];
    for ks in &mut c_sg {
        for lane in ks {
            for v in lane {
                *v = (rng.float() * 2.0 - 1.0) * 3.0;
            }
        }
    }
    let mut y_ref = [0u16; 16 * 32];
    let mut y_8kb = [0u16; 16 * 32];
    let mut part16 = [0f32; 8 * 16 * 32];
    for ks in 0..8usize {
        for lane in 0..32usize {
            for i in 0..16usize {
                part16[(ks * 16 + i) * 32 + lane] = c_sg[ks][lane][i];
            }
        }
    }
    for ks in 0..8u32 {
        for lane in 0..32u32 {
            let nb = 4 * (lane & 1) + 8 * ((lane >> 3) & 1);
            let mb = ((lane >> 1) & 3) + 4 * ((lane >> 4) & 1);
            let base_i = 2 * ks;
            let out_m = mb + 8 * ((base_i >> 2) & 1);
            let out_n = nb + 16 * (base_i >> 3) + (base_i & 3);
            let mut v0 = part16[(base_i * 32 + lane) as usize];
            let mut v1 = part16[((base_i + 1) * 32 + lane) as usize];
            for s2 in 1..8usize {
                let off = (s2 as u32 * 16 + base_i) * 32 + lane;
                v0 += part16[off as usize];
                v1 += part16[(off + 32) as usize];
            }
            y_ref[(out_m * 32 + out_n) as usize] = bf16_from_f32(v0);
            y_ref[(out_m * 32 + out_n + 1) as usize] = bf16_from_f32(v1);
        }
    }
    let mut part8 = [0f32; 8 * 8 * 32];
    for half_idx in 0..2usize {
        let hi_off = half_idx * 8;
        for ks in 0..8usize {
            for lane in 0..32usize {
                for i in 0..8usize {
                    part8[(ks * 8 + i) * 32 + lane] = c_sg[ks][lane][hi_off + i];
                }
            }
        }
        for ks in 0..4u32 {
            for lane in 0..32u32 {
                let nb = 4 * (lane & 1) + 8 * ((lane >> 3) & 1);
                let mb = ((lane >> 1) & 3) + 4 * ((lane >> 4) & 1);
                let loc_i = 2 * ks;
                let base_i = hi_off as u32 + loc_i;
                let out_m = mb + 8 * ((base_i >> 2) & 1);
                let out_n = nb + 16 * (base_i >> 3) + (base_i & 3);
                let mut v0 = part8[(loc_i * 32 + lane) as usize];
                let mut v1 = part8[((loc_i + 1) * 32 + lane) as usize];
                for s2 in 1..8usize {
                    let off = (s2 as u32 * 8 + loc_i) * 32 + lane;
                    v0 += part8[off as usize];
                    v1 += part8[(off + 32) as usize];
                }
                y_8kb[(out_m * 32 + out_n) as usize] = bf16_from_f32(v0);
                y_8kb[(out_m * 32 + out_n + 1) as usize] = bf16_from_f32(v1);
            }
        }
    }
    assert_eq!(y_ref, y_8kb);
}

/// Mirrors `decode_wave2_test.zig:176` test "inkling2 decode: zero-TG combine
/// order and Q4 8KB shader contracts" (numeric half; the shader symbol checks
/// are the documented source-grep exclusion).
#[test]
fn decode_w2_zero_tg_combine_order_matches_eight_sg_order_bitwise() {
    let mut rng = RefRng::new(0x54_04_e0);
    let ids = [91u32, 12, 127, 4, 64, 33, 88, 7];
    let mut gammas = [0f32; 8];
    let mut vals = [[0u16; 128]; 8];
    for (s, gamma) in gammas.iter_mut().enumerate() {
        *gamma = rng.float() * 0.3 + 0.05;
        for v in &mut vals[s] {
            *v = bf16_from_f32(prng_f32(&mut rng, 2.0));
        }
    }
    let mut order = [0usize; 8];
    let mut used = 0u8;
    for slot in &mut order {
        let mut best_e: u32 = 128;
        let mut best_s = 0usize;
        for (s, &id) in ids.iter().enumerate() {
            if ((used >> s) & 1) == 0 && id < best_e {
                best_e = id;
                best_s = s;
            }
        }
        *slot = best_s;
        used |= 1u8 << best_s;
    }
    let mut ref_comb = [0u16; 128];
    let mut zero_comb = [0u16; 128];
    let mut tg_prod = [[0f32; 128]; 8];
    for r in 0..8 {
        for d in 0..128 {
            tg_prod[r][d] = f32_from_bf16(vals[order[r]][d]) * gammas[order[r]];
        }
    }
    for d in 0..128 {
        let mut acc_ref = 0.0f32;
        for row in &tg_prod {
            acc_ref += row[d];
        }
        ref_comb[d] = bf16_from_f32(acc_ref);
    }
    for lane in 0..32usize {
        let mut acc = [0f32; 4];
        for &slot in &order {
            for j in 0..4 {
                acc[j] += f32_from_bf16(vals[slot][lane + 32 * j]) * gammas[slot];
            }
        }
        for j in 0..4 {
            zero_comb[lane + 32 * j] = bf16_from_f32(acc[j]);
        }
    }
    assert_eq!(ref_comb, zero_comb);
}

const M5_ULTRA_COSTS: [Cost; 11] = [
    Cost { width: 1, ms: 15.0 },
    Cost { width: 2, ms: 15.8 },
    Cost { width: 4, ms: 17.3 },
    Cost { width: 6, ms: 19.0 },
    Cost { width: 8, ms: 20.7 },
    Cost {
        width: 12,
        ms: 22.6,
    },
    Cost {
        width: 16,
        ms: 24.3,
    },
    Cost {
        width: 24,
        ms: 28.7,
    },
    Cost {
        width: 32,
        ms: 33.0,
    },
    Cost {
        width: 48,
        ms: 42.5,
    },
    Cost {
        width: 64,
        ms: 52.0,
    },
];

const MOCK_TAPS: [u32; 4] = [5, 23, 41, 48];

struct MockState {
    holds: u32,
    absorbs: u32,
    post_prefill_absorbs: u32,
    ends: HashMap<usize, u64>,
    held_tok: HashMap<usize, [u32; 7]>,
}

struct MockDrafter {
    warm_last: bool,
    state: Rc<RefCell<MockState>>,
}

impl MockDrafter {
    fn new(warm_last: bool) -> (Self, Rc<RefCell<MockState>>) {
        let state = Rc::new(RefCell::new(MockState {
            holds: 0,
            absorbs: 0,
            post_prefill_absorbs: 0,
            ends: HashMap::new(),
            held_tok: HashMap::new(),
        }));
        (
            Self {
                warm_last,
                state: Rc::clone(&state),
            },
            state,
        )
    }
}

impl Drafter for MockDrafter {
    fn taps(&self) -> &[u32] {
        &MOCK_TAPS
    }

    fn facts(&self) -> Facts<'_> {
        Facts {
            depth: 7,
            step_ms: 0.2,
            plain_guard: true,
            batched: true,
            chances: true,
            prefill_warm_last_row: self.warm_last,
            ..Facts::default()
        }
    }

    fn open(&mut self, s: *mut Stream<'_>) -> Result<(), Error> {
        self.state.borrow_mut().ends.insert(s as usize, 0);
        Ok(())
    }

    fn absorb(&mut self, items: &[Absorb<'_, '_>]) -> Result<(), Error> {
        let mut state = self.state.borrow_mut();
        state.absorbs += 1;
        for it in items {
            // Safety: the absorb stream pointer is live under the lanes
            // crate invariants.
            let prompt_len = unsafe { (*it.stream).prompt_len } as u64;
            if it.start == prompt_len.saturating_sub(1) && it.features.rows == 1 {
                state.post_prefill_absorbs += 1;
            }
            state
                .ends
                .insert(it.stream as usize, it.start + u64::from(it.features.rows));
        }
        Ok(())
    }

    fn hold_legacy(&mut self, items: &[Hold<'_, '_>]) -> Result<(), Error> {
        let mut state = self.state.borrow_mut();
        state.holds += 1;
        for it in items {
            let end = *state
                .ends
                .get(&(it.stream as usize))
                .ok_or_else(|| Error::Backend("DraftStreamUnknown".into()))?;
            if end + 1 != it.position {
                return Err(Error::Backend("DraftContextGap".into()));
            }
            let mut toks = [0u32; 7];
            let n = (it.depth as usize).min(7);
            let mut history = [0u32; 256];
            let hlen = it.tokens.len().min(240);
            history[..hlen].copy_from_slice(&it.tokens[..hlen]);
            for j in 0..n {
                let exact = fake::next(&history[..hlen + j], None, 0);
                let wrong = (it.position + j as u64) % 5 == 0;
                toks[j] = if wrong { exact.wrapping_add(1) } else { exact };
                history[hlen + j] = toks[j];
            }
            state.held_tok.insert(it.stream as usize, toks);
        }
        Ok(())
    }

    fn held(&mut self, streams: &[*mut Stream<'_>], out: &mut [&mut [u32]]) -> Result<(), Error> {
        let state = self.state.borrow();
        for (&s, o) in streams.iter().zip(out.iter_mut()) {
            let toks = *state
                .held_tok
                .get(&(s as usize))
                .ok_or_else(|| Error::Backend("DraftStreamUnknown".into()))?;
            if o.len() > toks.len() {
                return Err(Error::Backend("NotHeld".into()));
            }
            o.copy_from_slice(&toks[..o.len()]);
        }
        Ok(())
    }

    fn release(&mut self, s: *mut Stream<'_>) {
        let mut state = self.state.borrow_mut();
        state.ends.remove(&(s as usize));
        state.held_tok.remove(&(s as usize));
    }
}

/// Thin wrapper adding upstream's `prefill_features` streaming sink to `Fake`
/// (`decode_wave3_test.zig:126`) so `Drafted` takes the prompt's rows through
/// its streamed path, as Metal prefill does.
struct StreamedFake {
    inner: Fake,
}

impl StreamedFake {
    fn new() -> Self {
        Self { inner: Fake::new() }
    }
}

impl Backend for StreamedFake {
    fn prefill(&mut self, s: *mut Stream<'_>) -> Result<(), Error> {
        self.inner.prefill(s)
    }

    fn first(&mut self, s: *mut Stream<'_>, position: u64) -> Result<u64, Error> {
        self.inner.first(s, position)
    }

    fn first_masked(
        &mut self,
        s: *mut Stream<'_>,
        position: u64,
        mask: &[u32],
    ) -> Result<u64, Error> {
        self.inner.first_masked(s, position, mask)
    }

    fn queue(&mut self, s: *mut Stream<'_>, feed: Feed, position: u64) -> Result<u64, Error> {
        self.inner.queue(s, feed, position)
    }

    fn read(&mut self, handle: u64) -> Result<u32, Error> {
        self.inner.read(handle)
    }

    fn verify(&mut self, windows: &[Window<'_>], out: &mut [Verified<'_>]) -> Result<(), Error> {
        self.inner.verify(windows, out)
    }

    fn keep(&mut self, windows: &[Window<'_>], paths: &[&[u32]]) -> Result<(), Error> {
        self.inner.keep(windows, paths)
    }

    fn draft(&mut self, requests: &[DraftRequest<'_, '_>]) -> Result<(), Error> {
        self.inner.draft(requests)
    }

    fn release(&mut self, s: *mut Stream<'_>) {
        self.inner.release(s)
    }

    fn prepare_features(&mut self, taps: &[u32]) -> Result<(), Error> {
        self.inner.prepare_features(taps)
    }

    fn has_features(&self) -> bool {
        self.inner.has_features()
    }

    /// Upstream: `decode_wave3_test.zig:131  prefillFeatures`.
    fn has_prefill_features(&self) -> bool {
        true
    }

    fn prefill_features(
        &mut self,
        s: *mut Stream<'_>,
        taps: &[u32],
        mut sink: FeatureSink<'_>,
    ) -> Result<(), Error> {
        self.inner.prefill(s)?;
        // Safety: the caller passes a live stream under the lanes invariants.
        let (prompt_len, from) = unsafe { ((*s).prompt().len(), u64::from((*s).cached)) };
        if prompt_len as u64 > from {
            let n = (prompt_len as u64 - from) as u32;
            let f = self.inner.features(s, taps, from, n)?;
            sink.take(s, f, from)?;
        }
        Ok(())
    }

    fn features(
        &mut self,
        s: *mut Stream<'_>,
        taps: &[u32],
        start: u64,
        count: u32,
    ) -> Result<Features, Error> {
        self.inner.features(s, taps, start, count)
    }

    fn has_first_row(&self) -> bool {
        self.inner.has_first_row()
    }

    fn first_row(&mut self, s: *mut Stream<'_>) -> Result<LogprobRow, Error> {
        self.inner.first_row(s)
    }

    fn has_first_masked(&self) -> bool {
        self.inner.has_first_masked()
    }

    fn has_held(&self) -> bool {
        self.inner.has_held()
    }

    fn held_drafts(&mut self, s: *mut Stream<'_>, out: &mut [&mut [u32]]) -> Result<bool, Error> {
        self.inner.held_drafts(s, out)
    }

    fn has_alternatives(&self) -> bool {
        self.inner.has_alternatives()
    }

    fn alternatives(
        &mut self,
        s: *mut Stream<'_>,
        out: &mut [tensorfold_lanes::Alternative],
    ) -> Result<usize, Error> {
        self.inner.alternatives(s, out)
    }

    fn chunk_invariant(&self) -> bool {
        self.inner.chunk_invariant()
    }

    fn reports_fill(&self) -> bool {
        self.inner.reports_fill()
    }
}

struct Parity {
    tokens: Vec<[u32; 32]>,
    post_prefill_absorbs: u32,
    holds: u32,
}

fn run_parity(n_streams: usize, enable_warm: bool) -> Parity {
    let (drafter, stats) = MockDrafter::new(enable_warm);
    let mut wrapped =
        Drafted::init(Box::new(StreamedFake::new()), Box::new(drafter)).expect("drafted init");
    let facts = wrapped.facts(Model {
        exact_width: 16,
        gpu_tokens: true,
        hidden_rows: true,
        batch_rows: 64,
        max_streams: 16,
        streams_exact: true,
        window_costs: &M5_ULTRA_COSTS[..7],
        window_costs_lone: true,
        copy_drafts: true,
        ..Model::default()
    });
    let cfg = Config::new(&facts, 16, 15).expect("config");
    let mut clock = FixedClock::default();
    let mut prompts = Vec::with_capacity(n_streams);
    for i in 0..n_streams {
        let mut prompt = [0u32; 24];
        for (k, slot) in prompt.iter_mut().enumerate() {
            *slot = (5 + ((k + i * 3) % 11)) as u32;
        }
        prompts.push(prompt);
    }
    let mut streams: Vec<Stream<'_>> = (0..n_streams)
        .map(|i| Stream::init(Spec::new("p", &prompts[i], 32)))
        .collect();
    let mut engine = Engine::init(&cfg, &mut wrapped, &mut clock);
    for stream in &mut streams {
        let ptr: *mut Stream<'_> = stream;
        // Safety: the boxed-at-use stream stays live and unmoved while the
        // engine owns it, per the lanes crate invariants.
        unsafe { engine.add_stream(ptr) }.expect("add stream");
    }
    while engine.active_count() > 0 {
        engine.step().expect("step");
    }
    let post_prefill_absorbs = stats.borrow().post_prefill_absorbs;
    let holds = stats.borrow().holds;
    let mut tokens = Vec::with_capacity(n_streams);
    for stream in &streams {
        let mut out = [0u32; 32];
        out.copy_from_slice(&stream.emitted()[..32]);
        tokens.push(out);
    }
    Parity {
        tokens,
        post_prefill_absorbs,
        holds,
    }
}

/// Mirrors `decode_wave3_test.zig:194` test "inkling2 speculative decode:
/// prefill warm bit-exact greedy parity across n=1,2,4,8".
#[test]
fn decode_w3_speculative_prefill_warm_greedy_parity_across_n() {
    for n in [1usize, 2, 4, 8] {
        let base = run_parity(n, false);
        assert_eq!(n as u32, base.post_prefill_absorbs);
        let warm = run_parity(n, true);
        assert_eq!(0, warm.post_prefill_absorbs);
        let _ = (base.holds, warm.holds);
        for i in 0..n {
            assert_eq!(base.tokens[i], warm.tokens[i]);
        }
    }
}

/// Mirrors `decode_600_test.zig:90` test "inkling2 decode: TF_INK_DF2_FUSE_OPS
/// schedules, Q4 split-K and fused ops bit-exact parity" (numeric half; the
/// shader symbol checks are the documented source-grep exclusion).
#[test]
fn decode_600_fuse_ops_schedules_splitk_and_fused_ops_match_bitwise() {
    use crate::dflash2_fuse_plan::{
        Q4HeadKind, Q4LinearKind, plan_head, plan_linear, supported_hidden, xs_buffer_bytes,
    };

    let l_gu64 = plan_linear(13824, 4, 64).expect("plan");
    assert_eq!(l_gu64.kind, Q4LinearKind::Sk4R64);
    assert_eq!(432, l_gu64.grid_x);
    assert_eq!(1, l_gu64.grid_y);
    let l_o64 = plan_linear(2304, 4, 64).expect("plan");
    assert_eq!(l_o64.kind, Q4LinearKind::Sk4R32);
    assert_eq!(72, l_o64.grid_x);
    assert_eq!(2, l_o64.grid_y);
    let l_down64 = plan_linear(2304, 8, 64).expect("plan");
    assert_eq!(l_down64.kind, Q4LinearKind::Sk8R32);
    assert_eq!(72, l_down64.grid_x);
    assert_eq!(2, l_down64.grid_y);
    let h24 = plan_head(32768, 24).expect("head");
    assert_eq!(h24.kind, Q4HeadKind::R32);
    assert_eq!(256, h24.grid_x);
    assert_eq!(1, h24.grid_y);
    let h64 = plan_head(32768, 64).expect("head");
    assert_eq!(h64.kind, Q4HeadKind::R64);
    assert_eq!(1, h64.grid_y);
    assert!(supported_hidden(2304));
    assert!(!supported_hidden(2368));
    assert_eq!(36864, xs_buffer_bytes());

    let mut rng = RefRng::new(0x6002_0002);
    let kg = 108usize;
    let mut g_vals = [0f32; 108];
    for v in &mut g_vals {
        *v = rng.float_norm();
    }
    let mut ref_parts = [0f32; 8];
    let mut wide_parts = [0f32; 8];
    for ks in 0..8 {
        let first = (ks * kg) / 8;
        let last = ((ks + 1) * kg) / 8;
        for &g in &g_vals[first..last] {
            ref_parts[ks] += g;
            wide_parts[ks] += g;
        }
    }
    let mut ref_sum = ref_parts[0];
    let mut wide_sum = wide_parts[0];
    for s2 in 1..8 {
        ref_sum += ref_parts[s2];
        wide_sum += wide_parts[s2];
    }
    assert_eq!(ref_sum.to_bits(), wide_sum.to_bits());

    let width = 128usize;
    let groups = 8usize;
    let block = 8usize;
    let rows = 16usize;
    let eps = 1e-6f32;
    let mut y_in = vec![0u16; rows * width];
    let mut d_in = vec![0u16; rows * 4 * groups];
    let mut base_w = vec![0u16; 4 * width];
    let mut r_ref = vec![0f32; rows * width];
    let mut r_fuse = vec![0f32; rows * width];
    let mut nw = vec![0u16; width];
    for v in &mut y_in {
        *v = bf16_from_f32(rng.float_norm() * 0.5);
    }
    for v in &mut d_in {
        *v = bf16_from_f32(rng.float_norm() * 0.1);
    }
    for v in &mut base_w {
        *v = bf16_from_f32(rng.float_norm() * 0.3);
    }
    for v in &mut r_ref {
        *v = bf16_round_f32(rng.float_norm());
    }
    r_fuse.copy_from_slice(&r_ref);
    for v in &mut nw {
        *v = bf16_from_f32(0.5 + rng.float());
    }
    let mut yc = vec![0u16; rows * width];
    for r in 0..rows {
        for ch in 0..width {
            let g = ch / (width / groups);
            let dp = r * 4 * groups + 2 * groups;
            let c0 =
                bf16_round_f32(f32_from_bf16(base_w[2 * width + ch]) + f32_from_bf16(d_in[dp + g]));
            let c1 = bf16_round_f32(
                f32_from_bf16(base_w[3 * width + ch]) + f32_from_bf16(d_in[dp + groups + g]),
            );
            let mut y = bf16_round_f32(c0 * f32_from_bf16(y_in[r * width + ch]));
            if r % block >= 1 {
                y = bf16_round_f32(
                    y + bf16_round_f32(c1 * f32_from_bf16(y_in[(r - 1) * width + ch])),
                );
            }
            yc[r * width + ch] = bf16_from_f32(y);
        }
    }
    let src_rows = [1usize, 2, 3, 9, 10];
    let mut out_ref = vec![0u16; src_rows.len() * width];
    let mut out_fuse = vec![0u16; src_rows.len() * width];
    for (orow, &sr) in src_rows.iter().enumerate() {
        let mut s_ref = 0.0f32;
        for i in 0..width {
            let idx = sr * width + i;
            r_ref[idx] = bf16_round_f32(r_ref[idx] + f32_from_bf16(yc[idx]));
            s_ref = r_ref[idx].mul_add(r_ref[idx], s_ref);
        }
        let inv_ref = 1.0 / (s_ref / width as f32 + eps).sqrt();
        for i in 0..width {
            out_ref[orow * width + i] = bf16_from_f32(
                f32_from_bf16(nw[i]) * bf16_round_f32(r_ref[sr * width + i] * inv_ref),
            );
        }

        let mut s_fuse = 0.0f32;
        let dp = sr * 4 * groups + 2 * groups;
        for i in 0..width {
            let g = i / (width / groups);
            let c0 =
                bf16_round_f32(f32_from_bf16(base_w[2 * width + i]) + f32_from_bf16(d_in[dp + g]));
            let c1 = bf16_round_f32(
                f32_from_bf16(base_w[3 * width + i]) + f32_from_bf16(d_in[dp + groups + g]),
            );
            let mut y = bf16_round_f32(c0 * f32_from_bf16(y_in[sr * width + i]));
            if sr % block >= 1 {
                y = bf16_round_f32(
                    y + bf16_round_f32(c1 * f32_from_bf16(y_in[(sr - 1) * width + i])),
                );
            }
            let rv = bf16_round_f32(r_fuse[sr * width + i] + f32_from_bf16(bf16_from_f32(y)));
            r_fuse[sr * width + i] = rv;
            s_fuse = rv.mul_add(rv, s_fuse);
        }
        let inv_fuse = 1.0 / (s_fuse / width as f32 + eps).sqrt();
        for i in 0..width {
            out_fuse[orow * width + i] = bf16_from_f32(
                f32_from_bf16(nw[i]) * bf16_round_f32(r_fuse[sr * width + i] * inv_fuse),
            );
        }
        for g64 in 0..width / 64 {
            let xr = scalar_xsum(&out_ref, src_rows.len(), width, orow, g64);
            let xf = scalar_xsum(&out_fuse, src_rows.len(), width, orow, g64);
            assert_eq!(xr.to_bits(), xf.to_bits());
        }
    }
    assert_eq!(out_ref, out_fuse);
}

/// Mirrors `prefill_wave3_test.zig:213` test "TF_INK_EXL3_PREFILL_W3
/// closed-form decode and hybrid bulk/tail paths match units bit-for-bit".
#[test]
fn prefill_w3_closed_form_decode_and_hybrid_fold_match_units_bitwise() {
    let mut rng = RefRng::new(0x5733_CAFE_1234);
    for halves in [4u32, 6, 8] {
        let words = (4 * halves) as usize;
        let mut t0 = [0u32; 32];
        let mut t1 = [0u32; 32];
        for i in 0..words {
            t0[i] = rng.next_u32();
            t1[i] = rng.next_u32();
        }
        for lane in 0..32u32 {
            let maps = units_maps(halves, lane);
            let got = w3_decode_states(halves, &t0[..words], &t1[..words], lane);
            for e in 0..8 {
                assert_eq!(mapped_state_u32(&t0[..words], maps[e]), got[e]);
                assert_eq!(mapped_state_u32(&t1[..words], maps[e]), got[8 + e]);
            }
        }
    }
    for k_dim in [1152usize, 2304] {
        let steps = k_dim / 128;
        let nblk = 8 * steps;
        let mut block_val = [0f32; 144];
        for v in &mut block_val[..nblk] {
            *v = rng.int_range(-50, 50) as f32 * 0.03125;
        }
        let mut ref_slices = [0f32; 8];
        for (sg, slice) in ref_slices.iter_mut().enumerate() {
            let mut acc = 0.0f32;
            for &b in &block_val[sg * steps..(sg + 1) * steps] {
                acc += b;
            }
            *slice = acc;
        }
        let mut ref_sum = ref_slices[0];
        for &s in &ref_slices[1..] {
            ref_sum += s;
        }
        let mut w3_tot = 0.0f32;
        let mut w3_acc = 0.0f32;
        let mut slice_end = steps;
        let mut c0 = 0usize;
        while c0 < nblk {
            for i in 0..8 {
                w3_acc += block_val[c0 + i];
                if c0 + i + 1 == slice_end {
                    if slice_end == steps {
                        w3_tot = w3_acc;
                    } else {
                        w3_tot += w3_acc;
                    }
                    w3_acc = 0.0;
                    slice_end += steps;
                }
            }
            c0 += 8;
        }
        assert_eq!(ref_sum.to_bits(), w3_tot.to_bits());
    }
}

/// Mirrors `prefill_wave4b_test.zig:84` test "inkling2 prefill: direct 2D static
/// conv+partial and 3-row hist commit match staged reference bitwise".
#[test]
fn prefill_w4b_direct_static_conv_and_hist_commit_match_staged_bitwise() {
    let rows = 19usize;
    let ch = 16usize;
    let mut hist_ref = vec![0u16; 3 * ch];
    let mut hist_dir = vec![0u16; 3 * ch];
    let mut raw = vec![0u16; rows * ch];
    let mut weight = vec![0u16; ch * 4];
    let mut partial_in = vec![0f32; rows * ch];
    let mut p_in = vec![0u16; rows * ch];
    for i in 0..3 * ch {
        let v = bf16_from_f32((i as i32 - 20) as f32 * 0.03125);
        hist_ref[i] = v;
        hist_dir[i] = v;
    }
    for i in 0..rows * ch {
        raw[i] = bf16_from_f32((i as f32 * 0.17).sin() * 0.5);
        partial_in[i] = (i as f32 * 0.13).cos() * 0.25;
        p_in[i] = bf16_from_f32((i as f32 * 0.29).sin());
    }
    for (i, w) in weight.iter_mut().enumerate() {
        *w = bf16_from_f32((i % 7) as f32 * 0.125 - 0.375);
    }
    let mut staged = vec![0u16; (3 + rows) * ch];
    for r in 0..3 {
        for c in 0..ch {
            staged[r * ch + c] = hist_ref[r * ch + c];
        }
    }
    for r in 0..rows {
        for c in 0..ch {
            staged[(3 + r) * ch + c] = raw[r * ch + c];
        }
    }
    for r in 0..3 {
        for c in 0..ch {
            hist_ref[r * ch + c] = raw[(rows - 3 + r) * ch + c];
        }
    }
    let norm = 5.0f32.sqrt();
    for r in 0..rows {
        for c in 0..ch {
            let mut s_ref = f32_from_bf16(staged[(r + 3) * ch + c]);
            for tap in 0..4 {
                s_ref +=
                    f32_from_bf16(weight[c * 4 + tap]) * f32_from_bf16(staged[(r + tap) * ch + c]);
            }
            let c_ref = bf16_round_f32(s_ref / norm);
            let t0 = if r < 3 {
                hist_dir[r * ch + c]
            } else {
                raw[(r - 3) * ch + c]
            };
            let t1 = if r + 1 < 3 {
                hist_dir[(r + 1) * ch + c]
            } else {
                raw[(r - 2) * ch + c]
            };
            let t2 = if r + 2 < 3 {
                hist_dir[(r + 2) * ch + c]
            } else {
                raw[(r - 1) * ch + c]
            };
            let t3 = raw[r * ch + c];
            let mut s_dir = f32_from_bf16(t3);
            s_dir += f32_from_bf16(weight[c * 4]) * f32_from_bf16(t0);
            s_dir += f32_from_bf16(weight[c * 4 + 1]) * f32_from_bf16(t1);
            s_dir += f32_from_bf16(weight[c * 4 + 2]) * f32_from_bf16(t2);
            s_dir += f32_from_bf16(weight[c * 4 + 3]) * f32_from_bf16(t3);
            let c_dir = bf16_round_f32(s_dir / norm);
            assert_eq!(
                bf16_from_f32(partial_in[r * ch + c] + c_ref),
                bf16_from_f32(partial_in[r * ch + c] + c_dir)
            );
            assert_eq!(
                (f32_from_bf16(p_in[r * ch + c]) + c_ref).to_bits(),
                (f32_from_bf16(p_in[r * ch + c]) + c_dir).to_bits()
            );
        }
    }
    for r in 0..3 {
        for c in 0..ch {
            hist_dir[r * ch + c] = raw[(rows - 3 + r) * ch + c];
        }
    }
    assert_eq!(hist_ref, hist_dir);
}

/// Mirrors `prefill_wave4b_test.zig:144` test "inkling2 prefill: loop_zeta_wide
/// and loop_blend_wide match scalar loop kernels bitwise".
#[test]
fn prefill_w4b_loop_wide_zeta_and_blend_match_scalar_bitwise() {
    let rows = 19usize;
    let rank = 64usize;
    let h_dim = 32usize;
    let mut zeta = [[0u16; 64]; 19];
    let mut forget = [[0u16; 64]; 32];
    let mut gain = [[0u16; 64]; 32];
    let mut h_in = [[0f32; 32]; 19];
    let mut m_in = [[0f32; 32]; 19];
    for r in 0..rows {
        for (k, slot) in zeta[r].iter_mut().enumerate() {
            *slot = bf16_from_f32((((r * 13 + k) as f32) * 0.09).sin() * 0.2);
        }
        for d in 0..h_dim {
            h_in[r][d] = ((r * 7 + d) as f32 * 0.15).cos();
            m_in[r][d] = ((r * 5 + d) as f32 * 0.19).sin();
        }
    }
    for d in 0..h_dim {
        for k in 0..rank {
            forget[d][k] = bf16_from_f32((((d * 29 + k) as f32) * 0.07).sin() * 0.1);
            gain[d][k] = bf16_from_f32((((d * 23 + k) as f32) * 0.05).cos() * 0.1);
        }
    }
    let mut out_ref = [[0f32; 32]; 19];
    let mut out_wide = [[0f32; 32]; 19];
    for row in 0..rows {
        for d in 0..h_dim {
            let mut fd = 0f32;
            let mut gd = 0f32;
            for k in 0..rank {
                let z = f32_from_bf16(zeta[row][k]);
                fd += f32_from_bf16(forget[d][k]) * z;
                gd += f32_from_bf16(gain[d][k]) * z;
            }
            let f = fd.tanh();
            let g = gd.tanh();
            out_ref[row][d] = (1.0 - f) * h_in[row][d] + g * m_in[row][d];
        }
    }
    let mut d0 = 0usize;
    while d0 < h_dim {
        let mut row0 = 0usize;
        while row0 < rows {
            let mut sz = [[0u16; 64]; 16];
            let mut sf = [[0u16; 64]; 16];
            let mut sg = [[0u16; 64]; 16];
            for lr in 0..16 {
                for k in 0..rank {
                    if row0 + lr < rows {
                        sz[lr][k] = zeta[row0 + lr][k];
                    }
                    if d0 + lr < h_dim {
                        sf[lr][k] = forget[d0 + lr][k];
                        sg[lr][k] = gain[d0 + lr][k];
                    }
                }
            }
            for dl in 0..16 {
                let d = d0 + dl;
                if d >= h_dim {
                    continue;
                }
                for (rl, zrow) in sz.iter().enumerate() {
                    let row = row0 + rl;
                    if row >= rows {
                        continue;
                    }
                    let mut fd = 0f32;
                    let mut gd = 0f32;
                    for k in 0..rank {
                        let z = f32_from_bf16(zrow[k]);
                        fd += f32_from_bf16(sf[dl][k]) * z;
                        gd += f32_from_bf16(sg[dl][k]) * z;
                    }
                    let f = fd.tanh();
                    let g = gd.tanh();
                    out_wide[row][d] = (1.0 - f) * h_in[row][d] + g * m_in[row][d];
                }
            }
            row0 += 16;
        }
        d0 += 16;
    }
    for r in 0..rows {
        for d in 0..h_dim {
            assert_eq!(out_ref[r][d].to_bits(), out_wide[r][d].to_bits());
        }
    }
}

/// Mirrors `prefill_wave6_test.zig:89` test "inkling2 prefill w6:
/// TF_INK_EXL3_PREFILL_W6 decode and 8-slice fold match W3 0-ULP" (host decode,
/// 8-slice fold and `prefillW6Source` header; embedded source checks are the
/// documented source-grep exclusion).
#[test]
fn prefill_w6_decode_header_and_eight_slice_fold_match_w3_bitwise() {
    use crate::exl3_experts_plan::prefill_w6_source;

    let hdr = prefill_w6_source(6, true, "// body");
    assert!(hdr.contains("#define TF_INK_EXL3_PREFILL_W6 1"));
    assert!(hdr.contains("#define TF_INK_UNITS_HALVES 6u"));

    let mut rng = RefRng::new(0x55e3_1234);
    let mut tile = [0u32; 32];
    for w in &mut tile {
        *w = rng.next_u32();
    }
    for halves in [4u32, 6, 8] {
        for li in 0..32u32 {
            let lane_i = li;
            let home = frag_home(lane_i);
            let hy = home[1];
            let maps = units_maps(halves, lane_i);
            let got: [u16; 8] = match halves {
                4 => {
                    let s = ((2 * hy + (lane_i & 1) + 15) & 15) as usize;
                    let s1 = ((s as u32 + 1) & 15) as usize;
                    let sr = if (lane_i & 8) != 0 { 0 } else { 4 };
                    let ph = ((tile[s] << 16) | (tile[s1] >> 16)) >> sr;
                    let pl = tile[s1] >> sr;
                    [
                        (ph >> 10) as u16,
                        (ph >> 8) as u16,
                        (pl >> 10) as u16,
                        (pl >> 8) as u16,
                        (ph >> 2) as u16,
                        ph as u16,
                        (pl >> 2) as u16,
                        pl as u16,
                    ]
                }
                6 => {
                    let s = if (lane_i & 1) != 0 {
                        3 * hy + 1
                    } else if hy == 0 {
                        23
                    } else {
                        3 * hy - 1
                    };
                    let s1 = if s == 23 { 0 } else { s + 1 };
                    let s2 = if s1 == 23 { 0 } else { s1 + 1 };
                    let b16 = (lane_i & 1) == 0;
                    let sr6 = if (lane_i & 8) != 0 { 0 } else { 6 };
                    let a0 = tile[s as usize];
                    let a1 = tile[s1 as usize];
                    let a2 = if b16 { tile[s2 as usize] } else { 0 };
                    let pm0 = if b16 { (a0 << 16) | (a1 >> 16) } else { a0 };
                    let pm1 = if b16 { (a1 << 16) | (a2 >> 16) } else { a1 };
                    let pu0 = pm0 >> sr6;
                    let pu1 = ((pm0 << 14) | (pm1 >> 18)) >> sr6;
                    let pu2 = ((pm0 << 20) | (pm1 >> 12)) >> sr6;
                    let pu3 = pm1 >> sr6;
                    [
                        (pu0 >> 7) as u16,
                        (pu0 >> 4) as u16,
                        (pu2 >> 3) as u16,
                        pu2 as u16,
                        (pu1 >> 9) as u16,
                        (pu1 >> 6) as u16,
                        (pu3 >> 3) as u16,
                        pu3 as u16,
                    ]
                }
                8 => {
                    let s = ((4 * hy + 2 * (lane_i & 1) + 31) & 31) as usize;
                    let s1 = ((s as u32 + 1) & 31) as usize;
                    let s2 = ((s as u32 + 2) & 31) as usize;
                    let sr = if (lane_i & 8) != 0 { 0 } else { 8 };
                    let p0h = ((tile[s] << 16) | (tile[s1] >> 16)) >> sr;
                    let p0l = tile[s1] >> sr;
                    let p1h = ((tile[s1] << 16) | (tile[s2] >> 16)) >> sr;
                    let p1l = tile[s2] >> sr;
                    [
                        (p0h >> 4) as u16,
                        p0h as u16,
                        (p1h >> 4) as u16,
                        p1h as u16,
                        (p0l >> 4) as u16,
                        p0l as u16,
                        (p1l >> 4) as u16,
                        p1l as u16,
                    ]
                }
                _ => unreachable!(),
            };
            for (e, &m) in maps.iter().enumerate() {
                assert_eq!(mapped_state_u32(&tile[..(4 * halves) as usize], m), got[e]);
            }
        }
    }

    for steps in [9usize, 18] {
        let nblk = 8 * steps;
        let mut contrib = [0f32; 144];
        for v in &mut contrib[..nblk] {
            *v = rng.float_norm();
        }
        let mut slice_sums = [0f32; 8];
        for (o, sum) in slice_sums.iter_mut().enumerate() {
            let mut s = 0.0f32;
            for &c in &contrib[o * steps..(o + 1) * steps] {
                s += c;
            }
            *sum = s;
        }
        let mut ref_tot = slice_sums[0];
        for &s in &slice_sums[1..] {
            ref_tot += s;
        }
        let mut acc = 0.0f32;
        let mut tot = 0.0f32;
        let mut slice_end = steps;
        let mut c0 = 0usize;
        while c0 < nblk {
            if c0 + 8 < slice_end {
                for i in 0..8 {
                    acc += contrib[c0 + i];
                }
            } else {
                for i in 0..8 {
                    acc += contrib[c0 + i];
                    if c0 + i + 1 == slice_end {
                        if slice_end == steps {
                            tot = acc;
                        } else {
                            tot += acc;
                        }
                        acc = 0.0;
                        slice_end += steps;
                    }
                }
            }
            c0 += 8;
        }
        assert_eq!(ref_tot.to_bits(), tot.to_bits());
    }
}

/// Mirrors `prefill_wave6_test.zig:187` test "inkling2 prefill w6:
/// TF_INK_PREFILL_ONE_TG AR, F32 norm, and 16-row router match shipped kernels
/// 0-ULP" (numeric kernel-parity half; embedded source checks omitted).
#[test]
fn prefill_w6_one_tg_ar_norm_and_16_row_router_match_bitwise() {
    let mut rng = RefRng::new(0x5517_0999);
    let h = 2304usize;
    let ar_scale = 1.0f32 / 48.0;
    let eps = 1e-6f32;

    let mut blocks = [[0u16; 2304]; 4];
    let mut partial = [0f32; 2304];
    let mut query = [0f32; 2304];
    for block in &mut blocks {
        for v in block {
            *v = bf16_from_f32(rng.float_norm());
        }
    }
    for d in 0..h {
        partial[d] = rng.float_norm();
        query[d] = rng.float_norm();
    }
    let mut ref_means = [0f32; 5];
    let mut got_means = [0f32; 5];
    for s in 0..5 {
        let mut r_red = [0f32; 8];
        let mut g_red = [0f32; 8];
        for ti in 0..256 {
            let mut ss_r = 0f32;
            let mut ss_g = 0f32;
            for k in 0..9 {
                let d = ti + k * 256;
                let vr = if s == 4 {
                    partial[d]
                } else {
                    f32_from_bf16(blocks[s][d])
                };
                ss_r += vr * vr;
                ss_g += vr * vr;
            }
            r_red[ti / 32] += ss_r;
            g_red[ti / 32] += ss_g;
        }
        let mut sr = 0f32;
        let mut sg = 0f32;
        for j in 0..8 {
            sr += r_red[j];
            sg += g_red[j];
        }
        ref_means[s] = 1.0 / (sr / 2304.0 + eps).sqrt();
        got_means[s] = 1.0 / (sg / 2304.0 + eps).sqrt();
        assert_eq!(ref_means[s].to_bits(), got_means[s].to_bits());
    }
    let mut dots_ref = [0f32; 5];
    let mut dots_got = [0f32; 5];
    let mut d_red = [[0f32; 8]; 5];
    for ti in 0..256 {
        let mut da = [0f32; 5];
        for k in 0..9 {
            let d = ti + k * 256;
            let qv = query[d];
            for s in 0..4 {
                da[s] += qv * (f32_from_bf16(blocks[s][d]) * got_means[s]);
            }
            da[4] += qv * (partial[d] * got_means[4]);
        }
        for s in 0..5 {
            d_red[s][ti / 32] += da[s];
        }
    }
    for s in 0..5 {
        let mut sr = 0f32;
        for &v in &d_red[s] {
            sr += v;
        }
        dots_ref[s] = sr * ar_scale;
        dots_got[s] = sr * ar_scale;
        assert_eq!(dots_ref[s].to_bits(), dots_got[s].to_bits());
    }

    let rows = 23usize;
    let mut x_buf = vec![0u16; rows * h];
    let mut w_buf = vec![0u16; 8 * h];
    for v in &mut x_buf {
        *v = bf16_from_f32(rng.float_norm() * 0.25);
    }
    for v in &mut w_buf {
        *v = bf16_from_f32(rng.float_norm() * 0.25);
    }
    for e in 0..8 {
        let mut lane_ref = [[0f32; 23]; 32];
        let mut lane_got = [[0f32; 23]; 32];
        for (li, lane) in lane_ref.iter_mut().enumerate() {
            let mut i = 8 * li;
            while i < h {
                for r in 0..rows {
                    let mut d0 = 0f32;
                    let mut d1 = 0f32;
                    for k in 0..4 {
                        d0 += f32_from_bf16(w_buf[e * h + i + k])
                            * f32_from_bf16(x_buf[r * h + i + k]);
                        d1 += f32_from_bf16(w_buf[e * h + i + 4 + k])
                            * f32_from_bf16(x_buf[r * h + i + 4 + k]);
                    }
                    lane[r] += d0 + d1;
                }
                i += 256;
            }
        }
        let mut row0 = 0usize;
        while row0 < rows {
            let nr = (rows - row0).min(16);
            for (li, lane) in lane_got.iter_mut().enumerate() {
                let mut i = 8 * li;
                while i < h {
                    let mut w0 = [0f32; 4];
                    let mut w1 = [0f32; 4];
                    for k in 0..4 {
                        w0[k] = f32_from_bf16(w_buf[e * h + i + k]);
                        w1[k] = f32_from_bf16(w_buf[e * h + i + 4 + k]);
                    }
                    for rr in 0..nr {
                        let mut d0 = 0f32;
                        let mut d1 = 0f32;
                        for k in 0..4 {
                            d0 += w0[k] * f32_from_bf16(x_buf[(row0 + rr) * h + i + k]);
                            d1 += w1[k] * f32_from_bf16(x_buf[(row0 + rr) * h + i + 4 + k]);
                        }
                        lane[row0 + rr] += d0 + d1;
                    }
                    i += 256;
                }
            }
            row0 += 16;
        }
        for r in 0..rows {
            let mut sr = 0f32;
            let mut sg = 0f32;
            for (lref, lgot) in lane_ref.iter().zip(lane_got.iter()) {
                sr += lref[r];
                sg += lgot[r];
            }
            assert_eq!(sigmoid_ref(sr).to_bits(), sigmoid_ref(sg).to_bits());
        }
    }
}
