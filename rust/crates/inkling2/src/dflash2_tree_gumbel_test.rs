//! Host walks for DFlash2 multi-round tree verify and keyed Gumbel-coupled
//! sampling.
//!
//! Upstream: `zig/src/families/inkling2/dflash2_tree_gumbel_test.zig`
//! (258 lines). Mirrors:
//! - `:10` multi-round greedy tree verify matches serial decode bit-for-bit.
//! - `:162` Gumbel couple env controls default on with alpha 0.85 and
//!   validate bounds (through core `environment_read::value`, the port of
//!   `sys.environment.value`).
//! - `:172` keyed Gumbel PRNG is bit-exact to `lanes.gpu_full.raceUniform`.
//!   The second half of this walk checks compiled Metal shader source
//!   needles (`inkling2_dflash2`/`dflash2_fuse`), which are not embedded in
//!   this host crate and stay a documented source gap.
//! - `:186` `coupledRowProbs` and `buildCoupledTree` track the exact target
//!   Gumbel-Max winner and top_p filter.
//!
//! Labelled adaptations:
//! - Deterministic SplitMix64 replaces Zig's `DefaultPrng` in the greedy
//!   walk's random tree tokens; the walk asserts serial/tree token equality,
//!   not a golden draft stream.
//! - The environment walk calls `tensorfold_core::environment_read` with
//!   explicit raw text (`Option<&str>`) and compares alpha as `f32`, matching
//!   upstream `env.value(f32, ...)`; the production `dflash2_tree` env
//!   readers still read the process environment directly.
#![allow(clippy::needless_range_loop)]

use crate::dflash2_tree::{
    Calib, DEFAULT_GUMBEL_ALPHA, DEFAULT_GUMBEL_COUPLE, ENV_GUMBEL_ALPHA, ENV_GUMBEL_COUPLE,
    GumbelCtx, MAX_K, build_coupled_tree, build_meta, commit_conv_indices, coupled_row_probs,
    gumbel_noise, is_linear_prefix, key_base, race_uniform, validate_path,
};

fn bf16_round(x: f32) -> f32 {
    let bits = x.to_bits();
    let round = bits.wrapping_add(0x7fff).wrapping_add((bits >> 16) & 1);
    f32::from_bits(round & 0xffff_0000)
}

fn scalar_attn_ref(
    q: [f32; 4],
    ks: &[[f32; 4]],
    vs: &[[f32; 4]],
    lo: usize,
    hi: usize,
) -> [f32; 4] {
    let mut mx = f32::NEG_INFINITY;
    let mut acc = [0f32; 4];
    let mut l = 0f32;
    for p in lo..hi {
        let mut s = 0f32;
        for d in 0..4 {
            s += q[d] * ks[p][d];
        }
        s *= 0.5;
        let nm = mx.max(s);
        let alpha = if l > 0.0 { (mx - nm).exp() } else { 0.0 };
        let w = (s - nm).exp();
        l = l * alpha + w;
        for d in 0..4 {
            acc[d] = acc[d] * alpha + w * vs[p][d];
        }
        mx = nm;
    }
    for a in &mut acc {
        *a /= l;
    }
    acc
}

const V: u32 = 16;
const RING: usize = 32;

#[derive(Clone)]
struct Target {
    hist: [f32; 3],
    k: [[f32; 4]; RING],
    v: [[f32; 4]; RING],
    len: usize,
}

impl Default for Target {
    fn default() -> Self {
        Self {
            hist: [0.1, -0.2, 0.3],
            k: [[0f32; 4]; RING],
            v: [[0f32; 4]; RING],
            len: 0,
        }
    }
}

impl Target {
    fn tok_vec(tok: u32, pos: usize) -> [f32; 4] {
        let mut out = [0f32; 4];
        for d in 0..4 {
            let z = (((tok.wrapping_mul(7) + (pos as u32) * 3 + (d as u32) * 5) % 13) as i32 - 6)
                as f32;
            out[d] = bf16_round(z * 0.125);
        }
        out
    }

    fn argmax_from(vec: [f32; 4], conv_y: f32) -> u32 {
        let mut best = 0u32;
        let mut best_s = f32::NEG_INFINITY;
        for tok in 0..V {
            let tv = Self::tok_vec(tok, 0);
            let s =
                vec[0] * tv[0] + vec[1] * tv[1] + vec[2] * tv[2] + vec[3] * tv[3] + conv_y * tv[0];
            if s > best_s {
                best_s = s;
                best = tok;
            }
        }
        best
    }

    fn step_serial(&mut self, tok: u32) -> u32 {
        let pos = self.len;
        let x = Self::tok_vec(tok, pos);
        let raw = x[0];
        let conv_y =
            bf16_round(self.hist[0] * 0.2 + self.hist[1] * -0.3 + self.hist[2] * 0.5 + raw * 0.7);
        self.hist = [self.hist[1], self.hist[2], raw];
        self.k[pos % RING] = [conv_y, x[1], x[2], x[3]];
        self.v[pos % RING] = [x[3], conv_y, x[0], x[1]];
        let att = scalar_attn_ref(x, &self.k, &self.v, 0, pos + 1);
        self.len += 1;
        Self::argmax_from(att, conv_y)
    }
}

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn uint_less_than(&mut self, bound: u32) -> u32 {
        ((self.next_u64() >> 32) as u32) % bound
    }
}

/// Upstream `dflash2_tree_gumbel_test.zig:10`.
#[test]
fn df2_tree_multi_round_greedy_tree_verify_matches_serial_decode_bit_for_bit() {
    let mut serial = Target::default();
    let mut treed = Target::default();
    let prompt = [3u32, 7, 11, 2];
    let mut s_pending = 0u32;
    let mut t_pending = 0u32;
    for tok in prompt {
        s_pending = serial.step_serial(tok);
        t_pending = treed.step_serial(tok);
    }
    assert_eq!(s_pending, t_pending);

    let n_gen = 24usize;
    let mut serial_out = [0u32; 24];
    serial_out[0] = s_pending;
    for i in 1..n_gen {
        serial_out[i] = serial.step_serial(serial_out[i - 1]);
    }

    // Verify with branching W=8 trees, walking greedy matches and compacting
    // conv+KV after each round.
    let mut tree_out = [0u32; 24];
    tree_out[0] = t_pending;
    let mut emitted = 1usize;
    let mut rng = Rng::new(0x0002_2456);
    let parents = [-1i32, 0, 1, 2, 0, 4, 1, 5];

    while emitted < n_gen {
        let mut toks = [0u32; 8];
        toks[0] = tree_out[emitted - 1];
        for r in 1..parents.len() {
            toks[r] = rng.uint_less_than(V);
        }
        // Inject occasional true tokens along branch [0, 4, 5, 7] to exercise
        // non-contiguous compaction!
        if emitted < n_gen {
            toks[4] = serial_out[emitted];
        }
        if emitted + 1 < n_gen {
            toks[5] = serial_out[emitted + 1];
        }
        if emitted + 2 < n_gen {
            toks[7] = serial_out[emitted + 2];
        }

        let base_pos = treed.len;
        let meta = build_meta(&parents, base_pos as u32).unwrap();
        let mut staged = [0f32; 3 + 8];
        staged[..3].copy_from_slice(&treed.hist);
        let mut xs = [[0f32; 4]; 8];
        let mut conv_ys = [0f32; 8];
        for r in 0..parents.len() {
            xs[r] = Target::tok_vec(toks[r], base_pos + meta.depths[r] as usize);
            staged[3 + r] = xs[r][0];
        }
        for r in 0..parents.len() {
            let tp = meta.conv_taps[r];
            conv_ys[r] = bf16_round(
                staged[tp[0] as usize] * 0.2
                    + staged[tp[1] as usize] * -0.3
                    + staged[tp[2] as usize] * 0.5
                    + staged[tp[3] as usize] * 0.7,
            );
            treed.k[(base_pos + r) % RING] = [conv_ys[r], xs[r][1], xs[r][2], xs[r][3]];
            treed.v[(base_pos + r) % RING] = [xs[r][3], conv_ys[r], xs[r][0], xs[r][1]];
        }
        let mut sampled = [0u32; 8];
        for r in 0..parents.len() {
            let pos = base_pos + meta.depths[r] as usize;
            let mut lin_k = treed.k;
            let mut lin_v = treed.v;
            for dep in 0..meta.depths[r] as usize + 1 {
                let ar = meta.anc_row[r][dep] as usize;
                lin_k[base_pos + dep] = treed.k[(base_pos + ar) % RING];
                lin_v[base_pos + dep] = treed.v[(base_pos + ar) % RING];
            }
            let att = scalar_attn_ref(xs[r], &lin_k, &lin_v, 0, pos + 1);
            sampled[r] = Target::argmax_from(att, conv_ys[r]);
        }

        // Greedy tree acceptance walk.
        let mut path_buf = [0u32; 8];
        let mut plen = 0usize;
        let mut cur = 0u32;
        loop {
            path_buf[plen] = cur;
            plen += 1;
            let next_tok = sampled[cur as usize];
            if emitted < n_gen {
                tree_out[emitted] = next_tok;
                emitted += 1;
            }
            if emitted >= n_gen {
                break;
            }
            let mut child: Option<u32> = None;
            for r in 1..parents.len() {
                if parents[r] == cur as i32 && toks[r] == next_tok {
                    child = Some(r as u32);
                    break;
                }
            }
            if let Some(ch) = child {
                cur = ch;
            } else {
                break;
            }
        }
        let path = &path_buf[..plen];
        validate_path(&parents, path).unwrap();
        let idx = commit_conv_indices(path).unwrap();
        for s in 0..3 {
            treed.hist[s] = staged[idx[s] as usize];
        }
        if !is_linear_prefix(path) {
            for (k, r) in path.iter().enumerate() {
                let src = (base_pos + *r as usize) % RING;
                let dst = (base_pos + k) % RING;
                if src != dst {
                    treed.k[dst] = treed.k[src];
                    treed.v[dst] = treed.v[src];
                }
            }
        }
        treed.len += plen;
    }

    assert_eq!(serial_out, tree_out);
}

/// Upstream `dflash2_tree_gumbel_test.zig:162`.
#[test]
fn df2_tree_gumbel_couple_env_controls_default_on_with_alpha_085_and_validate_bounds() {
    use tensorfold_core::environment_read;
    for raw in [None, Some(""), Some(" \t"), Some("1")] {
        assert!(
            environment_read::value::<bool>(ENV_GUMBEL_COUPLE, raw, DEFAULT_GUMBEL_COUPLE).unwrap()
        );
    }
    assert!(
        !environment_read::value::<bool>(ENV_GUMBEL_COUPLE, Some("0"), DEFAULT_GUMBEL_COUPLE)
            .unwrap()
    );
    assert!(
        environment_read::value::<bool>(ENV_GUMBEL_COUPLE, Some("2"), DEFAULT_GUMBEL_COUPLE)
            .is_err()
    );

    let alpha = |raw: Option<&str>| {
        environment_read::value::<f64>(ENV_GUMBEL_ALPHA, raw, f64::from(DEFAULT_GUMBEL_ALPHA))
            .map(|v| v as f32)
    };
    assert!((alpha(None).unwrap() - 0.85).abs() < 1e-6);
    assert!((alpha(Some("1.0")).unwrap() - 1.0).abs() < 1e-6);
    for raw in ["0", "-0.5", "2.5", "nan"] {
        assert!(alpha(Some(raw)).is_err());
    }
}

/// Upstream `dflash2_tree_gumbel_test.zig:172` (PRNG half; shader-source
/// needles excluded).
#[test]
fn df2_tree_keyed_gumbel_prng_is_bit_exact_to_lanes_gpu_full() {
    use tensorfold_lanes::gpu_full;
    for seed in [0u64, 1, 42, 0x1234_5678_9abc_def0] {
        for pos in [1u32, 17, 513, 4096] {
            let kb_t = key_base(seed, pos);
            for tok in [0u32, 1, 42, 9999, 200057] {
                assert_eq!(
                    gpu_full::race_uniform(seed, pos, tok),
                    race_uniform(kb_t, tok)
                );
            }
        }
    }
}

/// Upstream `dflash2_tree_gumbel_test.zig:186`.
#[test]
fn df2_tree_coupled_row_probs_and_build_coupled_tree_track_target_gumbel_max_and_top_p() {
    let slots = 7usize;
    let k = 4usize;
    let ustride = 32usize;
    let mut cands = vec![0u32; slots * ustride];
    let mut probs = vec![0f32; slots * k * k];
    for pos in 0..slots {
        for ci in 0..k {
            cands[pos * ustride + ci] = (500 + pos * 31 + ci * 7) as u32;
        }
        for pi in 0..k {
            let base = (pos * k + pi) * k;
            probs[base..base + 4].copy_from_slice(&[0.50, 0.30, 0.185, 0.015]);
        }
    }
    let gctx = GumbelCtx {
        seed: 42,
        pos0: 100,
        inv_t: 1.0,
        top_p: 0.95,
        min_log: f64::NEG_INFINITY,
        top_k: 0,
        alpha: 1.0,
    };

    let mut saw_non_greedy_win = false;
    for pos in 0..slots {
        let kb = key_base(gctx.seed, gctx.pos0 + pos as u32);
        let mut g_row = [0f64; 4];
        for ci in 0..k {
            g_row[ci] = gumbel_noise(kb, cands[pos * ustride + ci]);
        }
        let mut out_p = [0f32; MAX_K];
        coupled_row_probs(
            gctx,
            &cands[pos * ustride..pos * ustride + k],
            &probs[pos * k * k..pos * k * k + k],
            &g_row,
            k,
            200000,
            &mut out_p,
        );
        assert_eq!(0.0, out_p[3]);

        let mut best_i = 0usize;
        let mut best_s = f64::NEG_INFINITY;
        for ci in 0..3 {
            let s = f64::from(probs[pos * k * k + ci]).ln() + g_row[ci];
            if s > best_s {
                best_s = s;
                best_i = ci;
            }
        }
        if best_i != 0 {
            saw_non_greedy_win = true;
        }
        for ci in 0..3 {
            if ci != best_i {
                assert!(out_p[best_i] >= out_p[ci]);
            }
        }
    }
    assert!(saw_non_greedy_win);

    let cal = Calib::init(0.85);
    let built = build_coupled_tree(gctx, &cands, &probs, &cal, slots, k, ustride, 7, 200000);
    assert!(built.len >= 1 && built.len <= 7);
    let kb0 = key_base(gctx.seed, gctx.pos0);
    let mut win0 = 0usize;
    let mut best0 = f64::NEG_INFINITY;
    for ci in 0..3 {
        let s = f64::from(probs[ci]).ln() + gumbel_noise(kb0, cands[ci]);
        if s > best0 {
            best0 = s;
            win0 = ci;
        }
    }
    assert_eq!(cands[win0], built.tokens[0]);
    assert_eq!(-1, built.parents[0]);
    let mut row_parents = [0i32; 8];
    row_parents[0] = -1;
    for i in 0..built.len {
        row_parents[i + 1] = if built.parents[i] < 0 {
            0
        } else {
            built.parents[i] + 1
        };
    }
    let _ = build_meta(&row_parents[..built.len + 1], 100).unwrap();
}
