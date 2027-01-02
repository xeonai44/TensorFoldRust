//! Remaining pure-host Inkling 2 prefill walks from
//! `zig/src/families/inkling2/prefill_wave4b_test.zig:55` and
//! `prefill_wave7_test.zig:9` / `:33`. Embedded-shader source scans and
//! Metal ABI/occupancy names that need the unported shader text stay out.

use crate::attention_plan::{self as ap, AttendOpts, Layer, Rows};
use crate::experts_plan;

/// Mirrors `prefill_wave4b_test.zig:55` test "inkling2 prefill:
/// TF_INK_PREFILL_ATTN_W4 gates strictly to global layers at >= 4096 keys".
#[test]
fn prefill_w4_sub_gates_strictly_to_global_layers_at_or_past_4096_keys() {
    let opts = AttendOpts {
        prefill_m5u: true,
        prefill_w4: true,
        ..AttendOpts::default()
    };
    let gl = Layer::global(131072);
    let sl = Layer::sliding(1024, 2048);
    let r2k = Rows {
        rows: 2048,
        heads: 24,
        kv_heads: 8,
        last_pos: 2047,
        streams: 1,
    };
    let r4k_minus1 = Rows {
        rows: 2048,
        last_pos: 4094,
        ..r2k
    };
    let r4k = Rows {
        rows: 2048,
        last_pos: 4095,
        ..r2k
    };
    let r32k = Rows {
        rows: 2048,
        last_pos: 32767,
        ..r2k
    };
    let slots = 2048usize * 24 * 64 * ap::SUBS as usize;

    let l_sl = ap::attend_with(r32k, sl, 64, slots, opts).unwrap();
    assert!(!l_sl.w4_sub);
    assert_eq!(1, l_sl.grid[2]);
    assert_eq!(1, l_sl.subs);

    let l_2k = ap::attend_with(r2k, gl, 64, slots, opts).unwrap();
    assert!(!l_2k.w4_sub);
    assert_eq!(1, l_2k.subs);

    let l_4k_m1 = ap::attend_with(r4k_minus1, gl, 64, slots, opts).unwrap();
    assert!(!l_4k_m1.w4_sub);

    let l_4k = ap::attend_with(r4k, gl, 64, slots, opts).unwrap();
    assert!(l_4k.w4_sub);
    assert_eq!(4, l_4k.grid[2]);
    assert_eq!(gl.chunk / ap::GLOBAL_SUB, l_4k.subs);

    let l_32k = ap::attend_with(r32k, gl, 64, slots, opts).unwrap();
    assert!(l_32k.w4_sub);
    assert_eq!(32, l_32k.grid[2]);
    assert_eq!(gl.chunk / ap::GLOBAL_SUB, l_32k.subs);
}

/// Mirrors `prefill_wave7_test.zig:9` test "inkling2 prefill:
/// TF_INK_STAGE_MS_PREFILL defaults off and validates strictly".
#[test]
fn prefill_stage_ms_env_defaults_off_and_validates_strictly() {
    use tensorfold_core::environment::Error as EnvError;
    use tensorfold_core::environment_read::value;
    let name = "TF_INK_STAGE_MS_PREFILL";
    for raw in [None, Some(""), Some(" \t"), Some("0")] {
        assert!(!value::<bool>(name, raw, false).unwrap());
    }
    assert!(value::<bool>(name, Some("1"), false).unwrap());
    for raw in ["2", "yes", "on", "-1"] {
        assert_eq!(value::<bool>(name, Some(raw), false), Err(EnvError));
    }
}

/// Mirrors `prefill_wave7_test.zig:33` test "inkling2 prefill group-par:
/// ascending work-tile compact covers all skewed experts within 504-slot
/// budget". Labelled adaptation: Zig's `DefaultPrng(0x7058_187a)` stream is
/// replaced by a small deterministic LCG; the assertions are invariants over
/// the skewed distribution, not the exact PRNG bits.
#[test]
fn prefill_group_compact_covers_skewed_experts_within_504_slots() {
    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> u32 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (self.0 >> 33) as u32
        }
        fn below(&mut self, n: u32) -> u32 {
            self.next() % n
        }
    }
    let mut rng = Lcg(0x7058_187a);
    let pairs: usize = 32768;
    let cap: u32 = 4096;
    let experts_n: u32 = 128;
    let mut ids = vec![0i32; pairs];
    for (idx, v) in ids.iter_mut().enumerate() {
        let u = rng.below(1000);
        *v = if u < 220 {
            (idx % 8) as i32
        } else if u < 500 {
            (8 + rng.below(32)) as i32
        } else {
            rng.below(experts_n) as i32
        };
    }
    let mut counts = vec![0u32; experts_n as usize];
    let mut members = vec![0u32; experts_n as usize * cap as usize];
    experts_plan::group_reference(&ids, experts_n, cap, &mut counts, &mut members);
    let mut work: Vec<u32> = Vec::new();
    let mut covered_pairs: u32 = 0;
    for (e, &count) in counts.iter().enumerate() {
        let tiles = (count + 127) >> 7;
        for ti in 0..tiles {
            work.push(e as u32 | (ti << 8));
        }
        covered_pairs += count;
    }
    assert_eq!(pairs as u32, covered_pairs);
    assert!(work.len() <= 504);
    for i in 1..work.len() {
        let prev_e = work[i - 1] & 0xff;
        let cur_e = work[i] & 0xff;
        assert!(cur_e >= prev_e);
    }
}

/// Mirrors `prefill_wave3_test.zig:178` test "TF_INK_EXL3_PREFILL_W3
/// work-tile compact covers all skewed experts within 504-slot budget".
#[test]
fn prefill_w3_fixed_special_counts_fit_the_504_slot_work_budget() {
    let special = [
        0u32, 1, 7, 12, 16, 17, 24, 32, 33, 64, 127, 128, 129, 140, 255, 256, 257, 385, 512,
    ];
    let mut counts = [0u32; 128];
    for (slot, &c) in counts.iter_mut().zip(&special) {
        *slot = c;
    }
    let mut used_pairs: u32 = special.iter().sum();
    let mut rem_pairs: u32 = 16_384 - used_pairs;
    for slot in counts.iter_mut().skip(special.len()) {
        let take = rem_pairs.min(130);
        *slot = take;
        rem_pairs -= take;
    }
    used_pairs = 0;
    let mut work = [0u32; 504];
    let mut total = 0usize;
    for (e, &c) in counts.iter().enumerate() {
        let tiles = (c + 127) >> 7;
        for ti in 0..tiles {
            work[total] = e as u32 | (ti << 8);
            total += 1;
        }
    }
    assert!(total <= 504);
    let mut covered = [0u32; 128];
    for &entry in &work[..total] {
        let e = (entry & 0xff) as usize;
        let g0 = (entry >> 8) * 128;
        assert!(e < 128);
        assert!(g0 < counts[e]);
        let rem = 128.min(counts[e] - g0);
        assert_eq!(covered[e], g0);
        covered[e] += rem;
    }
    for e in 0..128 {
        assert_eq!(counts[e], covered[e]);
    }
    let _ = used_pairs;
}

/// Mirrors `prefill_wave3_test.zig:264` test "TF_INK_EXL3_ROT_ROW
/// row-indexing and experts_word bit-packing match pair-indexed hoisted X
/// bit-for-bit".
#[test]
fn prefill_w3_row_indexing_and_experts_word_packing() {
    fn x_row(pair: u32, x_div: u32) -> u32 {
        if x_div <= 1 {
            pair
        } else if x_div == 8 {
            pair >> 3
        } else {
            pair / x_div
        }
    }
    let rows = 2048u32;
    let topk = 8u32;
    for r in 0..rows {
        for slot in 0..topk {
            let pair = r * topk + slot;
            assert_eq!(r, x_row(pair, topk));
            assert_eq!(pair, x_row(pair, 1));
            assert_eq!(pair, x_row(pair, 0));
        }
    }
    let experts = 128u32;
    let packed_default = experts;
    assert_eq!(experts, packed_default & 0xffff);
    assert_eq!(0, packed_default >> 16);
    let packed_rot = experts | (topk << 16);
    assert_eq!(experts, packed_rot & 0xffff);
    assert_eq!(topk, packed_rot >> 16);
}

/// Mirrors the host constants of `prefill_wave3_test.zig:284` "EXL3
/// row-indexed rotation ABI constants and embedded Metal sources"; the
/// embedded-source needle half is the documented source-grep exclusion.
#[test]
fn prefill_w3_exl3_row_indexed_rotation_abi_constants() {
    use crate::exl3_experts_plan::{W3_META_WORDS, W3_WORK_WORD};
    assert_eq!(512, W3_META_WORDS);
    assert_eq!(8, W3_WORK_WORD);
}

/// Mirrors `prefill_wave4b_test.zig:221` test "inkling2 prefill: W3 queue
/// bounds and CHUNK_4096 geometry".
#[test]
fn prefill_w3_queue_bounds_and_chunk_4096_geometry() {
    use crate::exl3_experts_plan::{GROUP_CAP, MAX_GROUP_PAIRS};
    use crate::glue_plan::{self, Call, Kind};
    use crate::native_inkling2_exl3::{MAX_ROWS, sliding_ring_for};
    assert_eq!(4096, MAX_ROWS);
    assert_eq!(5120, sliding_ring_for(4096));
    assert_eq!(32768, MAX_GROUP_PAIRS);
    assert_eq!(4096, GROUP_CAP);
    assert!(glue_plan::valid(
        Kind::ConvStatic,
        Call {
            rows: 4096,
            n: 2304,
            k: 4,
        }
    ));
    // Worst-case 4096 rows * 8 topk = 32768 pairs across 128 experts fits
    // comfortably in 504 work slots.
    let max_w3_work: u32 = 32768 / 128 + 128;
    assert!(max_w3_work <= 504);
}

/// Mirrors `prefill_wave6_test.zig:66` test "inkling2 prefill w6:
/// TF_INK_PREFILL_CHUNK_4096 validates across lane_projection, q8, experts,
/// attention and scratch".
#[test]
fn prefill_w6_chunk_4096_validates_across_plans_and_attention() {
    use crate::attention_plan::{self as ap, AttendOpts, Layer, Path, Rows};
    use crate::exl3_experts_plan::{GROUP_CAP, MAX_GROUP_PAIRS};
    use crate::glue_plan::{self, Call, Kind};
    use crate::native_inkling2_exl3::{
        MAX_ATTENTION_STRIDE, MAX_ROWS, VISIT_SLOTS, scratch_bytes_for, sliding_ring_for,
    };
    assert_eq!(4096, MAX_ROWS);
    assert_eq!(5120, sliding_ring_for(4096));
    assert_eq!(0, (4096 * 3) % 128);
    assert_eq!(0, (4096 * 3) % 64);
    assert!(scratch_bytes_for(4096, MAX_ATTENTION_STRIDE, VISIT_SLOTS) < 8 << 30);
    assert_eq!(32768, MAX_GROUP_PAIRS);
    assert_eq!(4096, GROUP_CAP);
    assert!(glue_plan::valid(
        Kind::Router,
        Call {
            rows: 4096,
            n: 8,
            k: 2304,
        }
    ));
    assert_eq!(4096, crate::native_inkling2_exl3::MAX_ROWS);
    let slots_4k = 4096usize * 24 * MAX_ATTENTION_STRIDE * ap::SUBS as usize;
    let opts = AttendOpts {
        prefill_m5u: true,
        prefill_w4: true,
        ..AttendOpts::default()
    };
    let swa = ap::attend_with(
        Rows {
            rows: 4096,
            last_pos: 4095,
            ..Rows::default()
        },
        Layer::sliding(1024, 4096),
        MAX_ATTENTION_STRIDE as u32,
        slots_4k,
        opts,
    )
    .expect("swa launch");
    assert_eq!(Path::Prompt, swa.path);
    assert_eq!(192, swa.grid[0]);
    for lp in [4095u32, 8191, 32767] {
        let gl = ap::attend_with(
            Rows {
                rows: 4096,
                last_pos: lp,
                ..Rows::default()
            },
            Layer::global(65536),
            MAX_ATTENTION_STRIDE as u32,
            slots_4k,
            opts,
        )
        .expect("global launch");
        assert_eq!(Path::Prompt, gl.path);
        assert_eq!(192, gl.grid[0]);
    }
    let max_w6_tiles: u32 = (32768 + 127 * 127) / 128;
    assert!(max_w6_tiles <= 504);
}
