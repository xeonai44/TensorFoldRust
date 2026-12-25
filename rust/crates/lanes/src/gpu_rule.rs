//! Host reference of the Mac GPU sampler tf_gpu_sample; it can pick differently
//! where scores tie within a few ulps.
//!
//! Port of `zig/src/core/lanes/gpu_rule.zig` (232 lines): the rule every GPU
//! sampler reads, the kernel's order-preserving float key and 24-bit uniform,
//! the bounded top-k heap, the thread-stride normalizer, the host draw and the
//! launch's packed rows.

use crate::gpu_select;
use tensorfold_engine::{key_bits, Sampling};

/// Candidates the kernel keeps (upstream `gpu_rule.zig:7  pub const candidates`).
pub const CANDIDATES: usize = 1024;

/// The candidates' near window every GPU sampler reads
/// (upstream `gpu_rule.zig:10  pub const near`).
pub const NEAR: f32 = 20.0;

/// A sampled request's rule as every GPU sampler reads it: the seed, 1 / T,
/// top_p, the near window, ln(min_p), top_k.
///
/// Upstream: `gpu_rule.zig:13  pub const Rule`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rule {
    pub seed: u64,
    pub inv_t: f32,
    pub top_p: f32,
    pub near: f32,
    pub min_log: f32,
    pub top_k: u32,
}

impl Rule {
    /// The Metal kernels' cfg row: 1 / T, top_p, the near window, ln(min_p).
    ///
    /// Upstream: `gpu_rule.zig:22  pub fn cfg`.
    pub fn cfg(self) -> [f32; 4] {
        [self.inv_t, self.top_p, self.near, self.min_log]
    }

    /// The seed as the Metal kernels take it: low half, then high half.
    ///
    /// Upstream: `gpu_rule.zig:27  pub fn seedHalves`.
    pub fn seed_halves(self) -> [u32; 2] {
        [self.seed as u32, (self.seed >> 32) as u32]
    }
}

/// `s`'s rule (1 / T floors the temperature at 1e-6; `min_log` is ln(min_p), or
/// -inf for none).
///
/// Upstream: `gpu_rule.zig:29  pub fn rule`.
pub fn rule(s: Sampling) -> Rule {
    Rule {
        seed: s.seed,
        inv_t: (1.0_f64 / s.temperature.max(1e-6)) as f32,
        top_p: s.top_p as f32,
        near: NEAR,
        min_log: s.min_log() as f32,
        top_k: s.top_k,
    }
}

/// The kernel's order-preserving key of a float (larger value, larger key).
///
/// Upstream: `gpu_rule.zig:33  pub fn key`.
pub fn key(v: f32) -> u32 {
    let b = v.to_bits();
    if b & 0x8000_0000 != 0 { !b } else { b | 0x8000_0000 }
}

/// The kernel's 24-bit uniform in (0, 1): (top 24 key bits + 0.5) / 2^24 in
/// float32.
///
/// Upstream: `gpu_rule.zig:39  pub fn uniform24`.
pub fn uniform24(seed: u64, position: u32, id: u32) -> f32 {
    let x = key_bits(seed, u64::from(position), u64::from(id));
    let top = (x >> 40) as u32;
    (top as f32 + 0.5) * (1.0 / 16_777_216.0)
}

/// Greedy rows: the first index of the largest value (MLX argmax).
///
/// Upstream: `gpu_rule.zig:46  pub fn argmax`.
pub fn argmax(values: &[f32]) -> u32 {
    let mut best: usize = 0;
    for (i, &v) in values.iter().enumerate() {
        if v > values[best] {
            best = i;
        }
    }
    best as u32
}

/// One candidate in the kernel's order: its scaled value and column.
///
/// Upstream: `gpu_rule.zig:55  pub const Cand`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Cand {
    pub v: f32,
    pub i: u32,
}

/// The kernel's candidate order: value descending, then id ascending.
///
/// Upstream: `gpu_rule.zig:58  pub fn better`.
pub fn better(a: Cand, b: Cand) -> bool {
    let ka = key(a.v);
    let kb = key(b.v);
    ka > kb || (ka == kb && a.i < b.i)
}

/// Moves the node at `at` below any child it is better than, so a heap's root is
/// its worst candidate.
///
/// Upstream: `gpu_rule.zig:65  fn sink`.
fn sink(heap: &mut [Cand], at: usize) {
    let mut i = at;
    while 2 * i + 1 < heap.len() {
        let mut w = 2 * i + 1;
        if w + 1 < heap.len() && better(heap[w], heap[w + 1]) {
            w += 1;
        }
        if !better(heap[i], heap[w]) {
            return;
        }
        heap.swap(i, w);
        i = w;
    }
}

/// Sorts candidates into the kernel's order.
fn sort_cands(out: &mut [Cand]) {
    out.sort_by(|a, b| {
        if better(*a, *b) {
            std::cmp::Ordering::Less
        } else if better(*b, *a) {
            std::cmp::Ordering::Greater
        } else {
            std::cmp::Ordering::Equal
        }
    });
}

/// Fills `out` (1 to `logits.len` long) with the sorted head of `better`'s order
/// over `logits * inv_t`; returns max.
///
/// Upstream: `gpu_rule.zig:84  pub fn topCands`.
pub fn top_cands(logits: &[f32], inv_t: f32, out: &mut [Cand]) -> f32 {
    let n = out.len();
    let mut m = f32::NEG_INFINITY;
    for (i, &l) in logits.iter().take(n).enumerate() {
        out[i] = Cand {
            v: l * inv_t,
            i: i as u32,
        };
        m = m.max(out[i].v);
    }
    if n < logits.len() {
        let mut at = n / 2;
        while at > 0 {
            at -= 1;
            sink(out, at);
        }
        let mut floor = key(out[0].v);
        for (i, &l) in logits.iter().enumerate().skip(n) {
            let v = l * inv_t;
            m = m.max(v);
            // an equal key has a later id than every kept one, so it ranks below the root
            if key(v) <= floor {
                continue;
            }
            out[0] = Cand {
                v,
                i: i as u32,
            };
            sink(out, 0);
            floor = key(out[0].v);
        }
    }
    sort_cands(out);
    m
}

/// One row's draw under the kernel's rule; `ids` maps columns to token ids (a
/// draft head's subset vocabulary).
///
/// Upstream: `gpu_rule.zig:109  pub fn sample`.
pub fn sample(logits: &[f32], s: Option<Sampling>, position: u32, ids: Option<&[u32]>) -> u32 {
    let Some(st) = s else {
        let at = argmax(logits);
        return match ids {
            Some(map) => map[at as usize],
            None => at,
        };
    };
    let r = rule(st);
    let inv_t = r.inv_t;
    let top_p = r.top_p;
    let min_log = r.min_log;
    let kc = r.top_k;
    let cap: usize = if kc == 0 || kc as usize > CANDIDATES {
        CANDIDATES
    } else {
        kc as usize
    };
    let mut m = f32::NEG_INFINITY;
    for &l in logits {
        m = m.max(l * inv_t);
    }
    let n: usize = logits.len().min(CANDIDATES).min(cap);
    let mut kept = [Cand::default(); CANDIDATES];
    let all = gpu_select::top(logits, inv_t, n, &mut kept); // the full sort's first n, in its order
    let mut norm: f32 = 0.0;
    if kc != 0 {
        for c in &all[..n] {
            norm += (c.v - m).exp();
        }
    } else {
        norm = thread_sum(logits, inv_t, m);
    }
    let mut keep: usize = n;
    if top_p > 0.0 && top_p < 1.0 {
        let mut cum: f32 = 0.0;
        for (j, c) in all[..n].iter().enumerate() {
            cum += (c.v - m).exp() / norm;
            if cum >= top_p {
                keep = j + 1;
                break;
            }
        }
    }
    if min_log > f32::NEG_INFINITY {
        let floor = m + min_log;
        let mut j: usize = 0;
        while j < keep && all[j].v >= floor {
            j += 1;
        }
        keep = j;
    }
    let mut best: usize = 0;
    let mut best_score = f32::NEG_INFINITY;
    for (t, c) in all[..keep].iter().enumerate() {
        let id = match ids {
            Some(map) => map[c.i as usize],
            None => c.i,
        };
        let score = c.v - (-uniform24(st.seed, position, id).ln()).ln();
        if t == 0 || score > best_score {
            best = t;
            best_score = score;
        }
    }
    let pick = all[best].i;
    match ids {
        Some(map) => map[pick as usize],
        None => pick,
    }
}

/// The row's normalizer in the kernel's order: 1024 strided thread sums, a
/// 32-lane butterfly, simdgroups in order.
///
/// Upstream: `gpu_rule.zig:158  pub fn threadSum`.
pub fn thread_sum(logits: &[f32], inv_t: f32, m: f32) -> f32 {
    let mut lanes = [0.0f32; 1024];
    for (i, &l) in logits.iter().enumerate() {
        let v = l * inv_t;
        lanes[i % 1024] += (v - m).exp();
    }
    lanes_sum(&lanes)
}

/// 1024 threads' partial sums reduced as the kernels reduce them: a 32-lane
/// butterfly, then simdgroups in order.
///
/// Upstream: `gpu_rule.zig:169  pub fn lanesSum`.
pub fn lanes_sum(lanes: &[f32; 1024]) -> f32 {
    let mut z: f32 = 0.0;
    for g in 0..32 {
        let mut simd: [f32; 32] = lanes[g * 32..][..32].try_into().unwrap();
        let mut offset: usize = 16;
        while offset > 0 {
            let mut next = [0.0f32; 32];
            for l in 0..32 {
                next[l] = simd[l] + simd[l ^ offset];
            }
            simd = next;
            offset /= 2;
        }
        z += simd[0];
    }
    z
}

/// The Metal samplers' per-row settings for up to `max` rows, as one launch
/// binds them (rows past the last zero). The port stores the packed arrays in
/// `Vec`s sized from the const capacity (stable Rust cannot spell `2 * MAX` in
/// an array length), keeping the same zero-padded contents.
///
/// Upstream: `gpu_rule.zig:184  pub fn Launch`.
pub struct Launch<const MAX: usize> {
    pub seeds: Vec<u32>,
    pub positions: Vec<u32>,
    pub cfgs: Vec<f32>,
    pub caps: Vec<u32>,
    pub rows: usize,
}

impl<const MAX: usize> Default for Launch<MAX> {
    fn default() -> Self {
        assert!(MAX >= 8);
        Launch {
            seeds: vec![0; 2 * MAX],
            positions: vec![0; MAX],
            cfgs: vec![0.0; 4 * MAX],
            caps: vec![0; MAX],
            rows: 0,
        }
    }
}

impl<const MAX: usize> Launch<MAX> {
    /// The next row: its seed halves, position, cfg row and top_k.
    ///
    /// Upstream: `gpu_rule.zig:193  pub fn put`.
    pub fn put(&mut self, s: Sampling, position: u64) {
        let r = rule(s);
        self.seeds[2 * self.rows..][..2].copy_from_slice(&r.seed_halves());
        self.positions[self.rows] = position as u32;
        self.cfgs[4 * self.rows..][..4].copy_from_slice(&r.cfg());
        self.caps[self.rows] = r.top_k;
        self.rows += 1;
    }

    /// The rows a launch binds: at least 8, as every Metal sampler launch pads
    /// them.
    ///
    /// Upstream: `gpu_rule.zig:204  pub fn padded`.
    pub fn padded(&self) -> usize {
        self.rows.max(8)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `gpu_rule.zig:209` test "the rule once: its values, and the Metal
    /// cfg row and seed halves it packs".
    #[test]
    fn the_rule_once_its_values_and_the_metal_cfg_row_and_seed_halves_it_packs() {
        let s = Sampling {
            seed: (1 << 63) | 5,
            temperature: 0.5,
            top_k: 7,
            top_p: 0.9,
            min_p: 0.05,
        };
        let r = rule(s);
        assert_eq!(2.0, r.inv_t);
        assert_eq!(0.9, r.top_p);
        assert_eq!(0.05_f64.ln() as f32, r.min_log);
        assert_eq!(7, r.top_k);
        assert_eq!(vec![2.0, 0.9, 20.0, r.min_log], r.cfg().to_vec());
        assert_eq!(vec![5u32, 1 << 31], r.seed_halves().to_vec());
        assert_eq!(
            1e6_f32,
            rule(Sampling {
                seed: 0,
                temperature: 0.0,
                ..Sampling::default()
            })
            .inv_t
        );
    }

    /// Mirrors `gpu_rule.zig:222` test "key order and uniform range".
    #[test]
    fn key_order_and_uniform_range() {
        assert!(key(1.0) > key(0.5));
        assert!(key(-0.5) > key(-1.0));
        assert!(key(0.0) > key(-0.0));
        let u = uniform24(1, 2, 3);
        assert!(u > 0.0 && u < 1.0);
    }

    /// Mirrors `gpu_launch_test.zig` test "sampler launch: a one-row launch binds
    /// exactly main's one-row bytes, in Flint's 32-row launch type".
    #[test]
    fn sampler_launch_a_one_row_launch_binds_exactly_mains_one_row_bytes_in_flints_32_row_launch_type() {
        let settings = [
            Sampling {
                seed: 1234,
                temperature: 1.0,
                top_k: 20,
                top_p: 0.95,
                min_p: 0.0,
            },
            Sampling {
                seed: 7,
                temperature: 0.7,
                top_k: 1,
                ..Sampling::default()
            },
            Sampling {
                seed: 9,
                temperature: 1.3,
                top_k: 1024,
                top_p: 0.5,
                ..Sampling::default()
            },
            Sampling {
                seed: 11,
                temperature: 1.0,
                top_k: 1025,
                top_p: 1.0,
                ..Sampling::default()
            },
            Sampling {
                seed: 13,
                temperature: 1.0,
                top_k: 0,
                top_p: 0.95,
                ..Sampling::default()
            },
            Sampling {
                seed: 23,
                temperature: 0.9,
                top_k: 40,
                top_p: 0.9,
                min_p: 0.05,
            },
            Sampling {
                seed: 25,
                temperature: 1e-7,
                top_k: 20,
                top_p: 0.95,
                ..Sampling::default()
            },
            Sampling {
                seed: 27,
                temperature: 100.0,
                top_k: 0,
                top_p: 0.8,
                min_p: 0.5,
            },
        ];
        for (i, s) in settings.into_iter().enumerate() {
            let position: u64 = 4096 + 17 * i as u64;
            let r = rule(s);
            let mut want_seeds = [0u32; 16];
            want_seeds[..2].copy_from_slice(&r.seed_halves());
            let mut want_positions = [0u32; 8];
            want_positions[0] = position as u32;
            let mut want_cfgs = [0.0f32; 32];
            want_cfgs[..4].copy_from_slice(&r.cfg());
            let mut want_caps = [0u32; 8];
            want_caps[0] = r.top_k;
            let mut l: Launch<32> = Launch::default();
            l.put(s, position);
            let n = l.padded();
            assert_eq!(8, n);
            assert_eq!(&want_seeds[..2 * n], &l.seeds[..2 * n]);
            assert_eq!(&want_positions[..n], &l.positions[..n]);
            assert_eq!(&want_cfgs[..4 * n], &l.cfgs[..4 * n]);
            assert_eq!(&want_caps[..n], &l.caps[..n]);
        }
    }

    /// Mirrors `gpu_launch_test.zig` test "sampler launch: many rows bind each
    /// row's settings at its own index, zeros past the last".
    #[test]
    fn sampler_launch_many_rows_bind_each_rows_settings_at_its_own_index_zeros_past_the_last() {
        let settings = [
            Sampling {
                seed: 1234,
                temperature: 1.0,
                top_k: 20,
                top_p: 0.95,
                min_p: 0.0,
            },
            Sampling {
                seed: 7,
                temperature: 0.7,
                top_k: 1,
                ..Sampling::default()
            },
            Sampling {
                seed: 9,
                temperature: 1.3,
                top_k: 1024,
                top_p: 0.5,
                ..Sampling::default()
            },
            Sampling {
                seed: 11,
                temperature: 1.0,
                top_k: 1025,
                top_p: 1.0,
                ..Sampling::default()
            },
            Sampling {
                seed: 13,
                temperature: 1.0,
                top_k: 0,
                top_p: 0.95,
                ..Sampling::default()
            },
            Sampling {
                seed: 23,
                temperature: 0.9,
                top_k: 40,
                top_p: 0.9,
                min_p: 0.05,
            },
            Sampling {
                seed: 25,
                temperature: 1e-7,
                top_k: 20,
                top_p: 0.95,
                ..Sampling::default()
            },
            Sampling {
                seed: 27,
                temperature: 100.0,
                top_k: 0,
                top_p: 0.8,
                min_p: 0.5,
            },
        ];
        let mut state: u64 = 32;
        let mut next = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            state
        };
        for rows in [1usize, 2, 7, 8, 9, 31, 32] {
            let mut many: Launch<32> = Launch::default();
            let mut picks = Vec::new();
            for i in 0..rows {
                let mut s = settings[(next() as usize) % settings.len()];
                s.seed = next();
                let position: u64 = 4096 + 3 * i as u64;
                many.put(s, position);
                let r = rule(s);
                picks.push((r, position));
            }
            assert_eq!(rows.max(8), many.padded());
            for (i, (r, position)) in picks.iter().enumerate() {
                let mut one_seeds = [0u32; 2];
                one_seeds.copy_from_slice(&r.seed_halves());
                assert_eq!(one_seeds, many.seeds[2 * i..][..2]);
                assert_eq!(*position as u32, many.positions[i]);
                assert_eq!(&r.cfg()[..], &many.cfgs[4 * i..][..4]);
                assert_eq!(r.top_k, many.caps[i]);
            }
            for i in rows..32 {
                assert_eq!(
                    0,
                    many.positions[i] | many.caps[i] | many.seeds[2 * i] | many.seeds[2 * i + 1]
                );
            }
            for f in &many.cfgs[4 * rows..] {
                assert_eq!(0, f.to_bits());
            }
        }
    }
}
