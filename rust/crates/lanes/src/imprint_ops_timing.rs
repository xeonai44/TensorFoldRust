//! `tf-startup-states ops` deterministic pieces: the columns, fixed workload
//! sizes and pure helpers for a seeded Imprint store.
//!
//! Core constants and helpers from `zig/src/core/imprint_ops_timing.zig`
//! (205 lines). The process-level `run`/`summary` drivers time the ported
//! `Imprint` store and write the runs file; they are tooling and are not
//! reproduced here.

use tensorfold_core::contract::zig_random::Random;

/// Each run's figures in print order: per call in µs, then whole calls in ms
/// (`imprint_ops_timing.zig:12  pub const columns`).
pub const COLUMNS: [&str; 12] = [
    "has_hit_us",
    "has_miss_us",
    "touch_us",
    "best_hit_us",
    "best_miss_us",
    "recall_us",
    "recall_cold_us",
    "has_miss_cold_us",
    "remove_ms",
    "reload_add_ms",
    "reload_finds_ms",
    "learn_scans_ms",
];

/// Longer than every seeded record, so `best` compares a token of each
/// (`imprint_ops_timing.zig:18`).
pub const PROMPT_LEN: u32 = 40_960;
/// Keys per run for `has` and `touch` (`imprint_ops_timing.zig:19`).
pub const SAMPLE: usize = 1000;
/// Prompts per run for `best` (`imprint_ops_timing.zig:20`).
pub const PROMPTS: usize = 200;
/// Calls per run after a cache sweep (`imprint_ops_timing.zig:21`).
pub const COLDS: usize = 20;
/// More than this chip's caches: the next call reads the records from DRAM
/// (`imprint_ops_timing.zig:22`).
pub const SWEEP_BYTES: usize = 512 << 20;

/// Nanoseconds per call as microseconds
/// (`imprint_ops_timing.zig:24  us`).
pub fn us(ns: i128, calls: usize) -> f64 {
    ns as f64 / 1e3 / calls as f64
}

/// Nanoseconds as milliseconds (`imprint_ops_timing.zig:28  ms`).
pub fn ms(ns: i128) -> f64 {
    ns as f64 / 1e6
}

/// The prompt's chunk starts for a record at `at`: the record's own, `at`
/// itself, then every 2,048 rows
/// (`imprint_ops_timing.zig:33  startsFor`).
pub fn starts_for(below: &[u32], at: u32) -> Vec<u32> {
    let mut out = Vec::with_capacity(below.len() + 24);
    out.extend_from_slice(below);
    let mut s = at;
    while s < PROMPT_LEN {
        out.push(s);
        s = s.saturating_add(2048);
    }
    out
}

/// Every cache line of `buf` read, so the next call finds no record in a
/// cache (`imprint_ops_timing.zig:42  evict`).
pub fn evict(buf: &[u64]) {
    let mut sum: u64 = 0;
    let mut i = 0usize;
    while i < buf.len() {
        sum = sum.wrapping_add(buf[i]);
        i += 8;
    }
    std::hint::black_box(sum);
}

/// Random prompt tokens below the vocabulary
/// (`imprint_ops_timing.zig:49  fresh`).
pub fn fresh(rng: &mut Random, n: usize) -> Vec<u32> {
    let mut t = Vec::with_capacity(n);
    for _ in 0..n {
        t.push(rng.uint_less_than_u32(151_000));
    }
    t
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Port-added: columns and workload constants match the Zig tool, and the
    /// chunk-start rule includes `at` before the 2,048 grid.
    #[test]
    fn columns_constants_and_chunk_starts_match_the_tool() {
        assert_eq!(COLUMNS.len(), 12);
        assert_eq!(COLUMNS[0], "has_hit_us");
        assert_eq!(COLUMNS[6], "recall_cold_us");
        assert_eq!(COLUMNS[11], "learn_scans_ms");
        assert_eq!(PROMPT_LEN, 40_960);
        assert_eq!(SAMPLE, 1000);
        assert_eq!(PROMPTS, 200);
        assert_eq!(COLDS, 20);
        assert_eq!(SWEEP_BYTES, 512 * 1024 * 1024);
        assert_eq!(starts_for(&[1, 2], 1024), vec![1, 2, 1024, 3072, 5120, 7168, 9216, 11264, 13312, 15360, 17408, 19456, 21504, 23552, 25600, 27648, 29696, 31744, 33792, 35840, 37888, 39936]);
        assert_eq!(starts_for(&[1], PROMPT_LEN), vec![1]);
        assert_eq!(us(2_000, 2), 1.0);
        assert_eq!(ms(2_500_000), 2.5);
        let mut buf = vec![1u64; 64];
        buf[0] = u64::MAX;
        evict(&buf);
        let mut rng = Random::new(0x0b5e);
        let tokens = fresh(&mut rng, 8);
        assert_eq!(tokens.len(), 8);
        assert!(tokens.iter().all(|t| *t < 151_000));
        let mut rng2 = Random::new(0x0b5e);
        assert_eq!(tokens, fresh(&mut rng2, 8));
    }
}
