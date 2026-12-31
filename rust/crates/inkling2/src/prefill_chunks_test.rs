//! `#5917`: a prompt's rows take the same attention arithmetic whatever the
//! Mac's prompt chunk (128, 512 or 4096 rows).
//!
//! Mirrors both host walks of `zig/src/families/inkling2/prefill_chunks_test.zig`
//! (110 lines). The tests use only the already-ported host attention planner
//! (`attention_plan::{attend, decode_chunk_capped, Layer, Path, Rows}`) and
//! `prefill_steps::step_end`; no GPU or device runtime is involved.

use crate::attention_plan::{
    self, GLOBAL_SUB, Layer, PROMPT_PAIRS, Path, Rows, SUBS, attend, decode_chunk_capped,
};
use crate::prefill_steps::step_end;

const CHUNK_SIZES: [usize; 3] = [128, 512, 4096];
const STRIDE: u32 = 64; // a Scratch's attention stride at any capacity of 4096 keys or more
const CAPACITY: u32 = 16384;
/// `metal_exl3/state.zig:24 pub const batch_rows = 64`.
const BATCH_ROWS: usize = 64;

/// How one row's attention is computed: the path its chunk takes, how its keys
/// are split, and its query tile.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Shape {
    decode: bool,
    split: u32,
    tile: usize,
}

/// Every row's shape when a prompt of `len` rows after `base` cached rows is
/// fed in this Mac's `rows` chunks (`prefill_chunks_test.zig:16 shapes`).
fn shapes(base: usize, len: usize, rows: usize, marks: &[&[u32]]) -> Vec<Shape> {
    let mut out = vec![
        Shape {
            decode: false,
            split: 0,
            tile: 0,
        };
        len
    ];
    let mut at = 0usize;
    while at < len {
        let end = step_end(base, at, len, rows, BATCH_ROWS, marks);
        assert!(end > at && end - at <= rows);
        let n = (end - at) as u32;
        let last = (base + end - 1) as u32;
        let plan = attend(
            Rows {
                rows: n,
                last_pos: last,
                ..Rows::default()
            },
            Layer::global(CAPACITY),
            STRIDE,
            n as usize * 24 * STRIDE as usize * SUBS as usize,
        )
        .expect("global prompt plan fits its partials");
        let decode = plan.path == Path::Decode;
        for (i, slot) in out.iter_mut().enumerate().take(end).skip(at) {
            *slot = Shape {
                decode,
                split: if decode {
                    decode_chunk_capped(last as usize, STRIDE, 0)
                } else {
                    GLOBAL_SUB
                },
                tile: if decode {
                    0
                } else {
                    base + at + (i - at) / PROMPT_PAIRS as usize * PROMPT_PAIRS as usize
                },
            };
        }
        at = end;
    }
    out
}

fn score(p: usize, k: usize) -> f32 {
    let mut h: u64 = ((p as u64) << 32) ^ (k as u64) ^ 0x9e37_79b9_7f4a_7c15;
    h = (h ^ (h >> 31)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    (((h >> 40) & 0x3ff) as i32 - 512) as f32 * 0.013
}

fn value(k: usize) -> f32 {
    (((k.wrapping_mul(2_654_435_761) >> 22) & 0x3ff) as i32 - 512) as f32 * 0.01
}

/// Row `p`'s attention over keys 0..p, split into `split`-key chunks from 0
/// and merged in ascending order (`prefill_chunks_test.zig:47 attend`).
fn attend_row(p: usize, split: u32) -> u32 {
    let split = split as usize;
    let mut m: f32 = f32::NEG_INFINITY;
    let mut l: f32 = 0.0;
    let mut o: f32 = 0.0;
    let mut lo = 0usize;
    while lo <= p {
        let hi = (p + 1).min(lo + split);
        let mut cm: f32 = f32::NEG_INFINITY;
        for k in lo..hi {
            cm = cm.max(score(p, k));
        }
        let mut cl: f32 = 0.0;
        let mut co: f32 = 0.0;
        for k in lo..hi {
            let w = (score(p, k) - cm).exp();
            cl += w;
            co += w * value(k);
        }
        let nm = m.max(cm);
        let a = (m - nm).exp();
        let b = (cm - nm).exp();
        l = l * a + cl * b;
        o = o * a + co * b;
        m = nm;
        lo += split;
    }
    (o / l).to_bits()
}

/// Mirrors `prefill_chunks_test.zig:73`: every prompt row takes the same
/// attention path, key split and query tile at 128, 512 and 4096-row chunks.
#[test]
fn every_prompt_row_takes_the_same_attention_path_key_split_and_query_tile_at_128_512_and_4096_row_chunks()
 {
    let lengths = [
        300usize, 540, 600, 700, 1000, 2048, 2571, 4100, 4160, 4161, 5000, 8192,
    ];
    let mark_sets: [&[u32]; 3] = [&[], &[1000], &[130, 2600]];
    for base in [0usize, 300] {
        for cuts in mark_sets {
            for len in lengths {
                let shifted: Vec<u32> = cuts.iter().map(|x| (*x as usize + base) as u32).collect();
                let mark_lists: [&[u32]; 1] = [&shifted];
                let want = shapes(base, len, CHUNK_SIZES[0], &mark_lists);
                for &rows in &CHUNK_SIZES[1..] {
                    let got = shapes(base, len, rows, &mark_lists);
                    for (i, (w, g)) in want.iter().zip(got.iter()).enumerate() {
                        assert_eq!(
                            w, g,
                            "base {base} len {len} row {i}: {rows}-row chunks {g:?}, 128-row chunks {w:?}"
                        );
                    }
                }
            }
        }
    }
}

/// Mirrors `prefill_chunks_test.zig:95`: the prompt's attention state and
/// last-row output are byte-identical at 128, 512 and 4096-row chunks.
#[test]
fn the_prompts_attention_state_and_last_row_output_are_byte_identical_at_128_512_and_4096_row_chunks()
 {
    let none: [&[u32]; 0] = [];
    for len in [540usize, 700, 2571] {
        let want = shapes(0, len, CHUNK_SIZES[0], &none);
        for &rows in &CHUNK_SIZES[1..] {
            let got = shapes(0, len, rows, &none);
            for p in len - 160..len {
                assert_eq!(
                    attend_row(p, want[p].split),
                    attend_row(p, got[p].split),
                    "len {len} rows {rows} row {p}"
                );
            }
        }
    }
}

/// Port-added: the planner constants the two upstream walks read stay in sync
/// with the ported host module.
#[test]
fn port_added_planner_constants_match_the_upstream_walks() {
    assert_eq!(STRIDE, 64);
    assert_eq!(CAPACITY, attention_plan::GLOBAL_CHUNK);
    assert_eq!(SUBS, 16);
    assert_eq!(BATCH_ROWS, 64);
}
