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
