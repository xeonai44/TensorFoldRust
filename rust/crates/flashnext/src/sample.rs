//! A sampled reply's draws on the GPU: tf_sample_full, or for top_k 1 to KMAX
//! the same token in two passes.
//!
//! Port of `zig/src/families/flashnext/sample.zig:1-357`'s host planning:
//! tf_topk_slices' geometry, the draw positions, the two-pass eligibility
//! rule, the greedy fallback rule and the keyed-draft switch. The Metal
//! `Draws` pipelines and the three GPU kernel tests (`sample.zig:151-357`)
//! need a Metal device and are covered by the host references in
//! `tensorfold_lanes::{gpu_rule, gpu_full, host_sample}` instead; the test
//! walks here pin the host planning.

use tensorfold_lanes::sampling::Sampling;

/// tf_topk_slices' geometry (nemotron_sample.metal): slices a row, threads a
/// slice, values a thread, its widest top_k (sample.zig:8-11).
pub const PG: usize = 32;
pub const PT: usize = 512;
pub const EMAX: usize = 16;
pub const KMAX: usize = 64;

/// fz_positions: a window's row i draws at the token after it, the cache
/// length (ar[1]) + 1 + i (sample.zig:50 positions).
#[must_use]
pub fn draw_position(cache_len: i32, row: usize) -> u32 {
    (cache_len + 1 + row as i32) as u32
}

/// Fill `pos[..rows]` as fz_positions writes them from `cache_len`.
pub fn positions(cache_len: i32, pos: &mut [u32]) {
    for (row, slot) in pos.iter_mut().enumerate() {
        *slot = draw_position(cache_len, row);
    }
}

/// Whether keyedDraws takes the two-pass path: `two_ok`, every top_k in
/// 1..=KMAX and below the row width, and the vocabulary within the slices'
/// capacity (sample.zig:63-77).
#[must_use]
pub fn two_pass(n: usize, top_ks: &[u32], two_ok: bool) -> bool {
    two_ok
        && n <= PG * PT * EMAX
        && top_ks
            .iter()
            .all(|&k| k != 0 && k as usize <= KMAX && (k as usize) < n)
}

/// A greedy row among keyed ones: its top token alone races (sample.zig:119).
#[must_use]
pub fn top_one() -> Sampling {
    Sampling {
        seed: 0,
        temperature: 1.0,
        top_k: 1,
        top_p: 1.0,
        min_p: 0.0,
    }
}

/// One row of the id-list draw: its rule (None drafts by top token) and its
/// host position (sample.zig:141 drawIds).
pub fn draw_ids_plan(
    ss: &[Option<Sampling>],
    lands: &[u64],
) -> Result<Vec<(Sampling, u32)>, SampleError> {
    if ss.len() != lands.len() {
        return Err(SampleError::BadDrawRows);
    }
    if ss.len() > crate::sources::MAXR {
        return Err(SampleError::BadDrawRows);
    }
    let mut out = Vec::with_capacity(ss.len());
    for (&s, &p) in ss.iter().zip(lands) {
        out.push((s.unwrap_or_else(top_one), p as u32));
    }
    Ok(out)
}

/// Why the host draw plan refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SampleError {
    BadDrawRows,
}

impl std::fmt::Display for SampleError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("BadDrawRows")
    }
}

impl std::error::Error for SampleError {}

/// FZ_KEYED_DRAFTS=0: a sampled reply or stream drafts by argmax, as before
/// (sample.zig:126 keyed).
#[must_use]
pub fn keyed_with(value: Option<&str>) -> bool {
    match value {
        Some(v) => !v.starts_with('0'),
        None => true,
    }
}

/// The process environment's keyed-draft switch (sample.zig:126 keyed).
#[must_use]
pub fn keyed() -> bool {
    keyed_with(std::env::var("FZ_KEYED_DRAFTS").ok().as_deref())
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensorfold_lanes::gpu_full;

    fn make(seed: u64, temperature: f64, top_k: u32, top_p: f64, min_p: f64) -> Sampling {
        Sampling {
            seed,
            temperature,
            top_k,
            top_p,
            min_p,
        }
    }

    fn engine(s: Sampling) -> tensorfold_lanes::Sampling {
        tensorfold_lanes::Sampling {
            seed: s.seed,
            temperature: s.temperature,
            top_k: s.top_k,
            top_p: s.top_p,
            min_p: s.min_p,
        }
    }

    /// Mirrors sample.zig:151 (port-added host-level walk; the Metal kernel
    /// comparison is not launched): a window's draws use the cache
    /// length + 1 + row (fz_positions' rule), and the keyed switch defaults
    /// on.
    #[test]
    fn a_windows_draws_use_the_cache_length_plus_one_plus_row() {
        let cases = [
            make(1, 1.0, 0, 1.0, 0.0),
            make(2, 0.7, 20, 0.95, 0.0),
            make(3, 0.6, 0, 0.9, 0.05),
            make((1u64 << 63) | 4, 1.3, 2000, 0.8, 0.0),
        ];
        for s in cases {
            for t in [17i32, 40_000] {
                let mut pos = [0u32; 5];
                positions(t, &mut pos);
                for (i, &p) in pos.iter().enumerate() {
                    assert_eq!((t + 1 + i as i32) as u32, p);
                }
                // the shared rule's host reference is definable at that position
                let logits = [0.0f32, 2.0, -1.0, 1.0];
                let pick = gpu_full::draw(&logits, Some(engine(s)), pos[0], None);
                assert!((pick as usize) < logits.len());
            }
        }
        assert!(keyed_with(None));
        assert!(keyed_with(Some("1")));
        assert!(keyed_with(Some("yes")));
        assert!(!keyed_with(Some("0")));
        assert!(!keyed_with(Some("0x")));
    }

    /// Mirrors sample.zig:214 (port-added host-level walk; the Metal kernel
    /// comparison is not launched): a sampled stream's draft over a
    /// cut head's ids draws under its keyed rule (None: the top token) keyed
    /// by those ids.
    #[test]
    fn a_sampled_streams_draft_over_the_draft_heads_ids_is_the_shared_rules_draw_keyed_by_those_ids() {
        let n = 3000u32;
        let ids: Vec<u32> = (0..n).map(|i| 3 * i + 7).collect();
        let mut x = 0x1234_5678_9abc_def0u64;
        let mut next = || {
            x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = x;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        };
        let mut row = vec![0.0f32; n as usize];
        for (i, v) in row.iter_mut().enumerate() {
            let u = (next() >> 40) as f32 / (1u64 << 24) as f32;
            *v = u * 2.0 - 1.0 + if i % 97 == 0 { 7.0 } else { 0.0 };
        }
        let cases = [
            make(9, 1.0, 20, 0.95, 0.0),
            make((1u64 << 63) | 2, 0.6, 0, 0.9, 0.05),
        ];
        for s in cases {
            for at in [3u64, 70_001] {
                let plan = draw_ids_plan(&[Some(s), None], &[at, at]).unwrap();
                assert_eq!(plan[0], (s, at as u32));
                assert_eq!(plan[1].0, top_one());
                let want = gpu_full::sample(&row, engine(s), at as u32, Some(&ids));
                assert!(ids.contains(&want));
                // a row 1 of the same scores, greedy: the top score's id
                let greedy = tensorfold_lanes::gpu_rule::sample(&row, None, at as u32, Some(&ids));
                let top = row
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                    .unwrap()
                    .0;
                assert_eq!(ids[top], greedy);
                assert_eq!(gpu_full::sample(&row, engine(plan[1].0), at as u32, Some(&ids)), greedy);
            }
        }
        assert_eq!(
            Err(SampleError::BadDrawRows),
            draw_ids_plan(&[None], &[])
        );
    }

    /// Mirrors sample.zig:278 (port-added host-level walk; the Metal kernel
    /// comparison is not launched): the two-pass top_k draw (top_k 1
    /// to KMAX) is taken for every rule whose top_k is in range, and the full
    /// draw otherwise.
    #[test]
    fn the_two_pass_top_k_draw_is_tf_sample_fulls_token_on_every_row() {
        let rules = [
            make(1, 1.0, 20, 0.95, 0.0),
            make(2, 0.7, 20, 0.95, 0.0),
            make(3, 0.6, 50, 0.9, 0.05),
            make(4, 1.3, 1, 1.0, 0.0),
            make(5, 0.3, 5, 0.5, 0.1),
            make((1u64 << 63) | 6, 2.0, 64, 1.0, 0.0),
            make(7, 1.0, 2, 0.6, 0.0),
            make(8, 1.0, 20, 0.999_999_9, 0.0),
            make(9, 0.8, 40, 0.95, 0.0),
            make(10, 1.0, 0, 0.9, 0.0), // past the two-pass draw: both tf_sample_full
        ];
        for n in [crate::sources::VOCAB, 79_616, 3000] {
            for r in rules {
                if r.top_k as usize >= n {
                    continue;
                }
                let want_two = two_pass(n, &[r.top_k], true);
                assert_eq!(r.top_k != 0, want_two, "n {n} top_k {}", r.top_k);
                assert!(!two_pass(n, &[r.top_k], false));
                // the host rule reference at that width still picks a token
                let row = vec![0.0f32; n.min(4096)];
                let pick = gpu_full::draw(&row, Some(engine(r)), 17, None);
                assert!((pick as usize) < row.len());
            }
        }
        assert!(two_pass(3000, &[64], true));
        assert!(!two_pass(64, &[64], true));
        assert!(!two_pass(PG * PT * EMAX + 1, &[20], true));
    }
}
