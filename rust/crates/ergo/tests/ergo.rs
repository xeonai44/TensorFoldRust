//! Ergo host tests mirroring `zig/src/families/ergo/*.zig` tests.

use tensorfold_ergo::config::{Config, Error as ConfigError, SYNTHETIC_SAMPLE};
use tensorfold_ergo::mxfp4::{self, Dtype, LayoutError, TensorDesc};
use tensorfold_ergo::parallel::{self, Error as ParallelError, PairPlan};
use tensorfold_ergo::{STATUS, SYNTHETIC_ONLY};
use tensorfold_cluster::canon::Range;

#[test]
fn ergo_config_synthetic_only_parses_the_sample_1_1t_geometry_and_rejects_invalid_shapes() {
    let c = Config::parse_json(SYNTHETIC_SAMPLE).unwrap();
    assert!(c.is_local_layer(0) && c.is_local_layer(1) && c.is_local_layer(2));
    assert!(!c.is_local_layer(3));
    assert!(!c.is_moe_layer(0) && c.is_moe_layer(1));
    let gib: u64 = 1 << 30;
    assert!(c.estimated_weight_bytes() > 540 * gib);
    assert!(c.estimated_weight_bytes() < 640 * gib);
    assert_eq!(
        Config::parse_json("{\"model_type\":\"llama\"}").unwrap_err(),
        ConfigError::UnsupportedModelType
    );
    assert_eq!(
        Config::parse_json("{\"model_type\":\"ergo\",\"num_experts\":200}").unwrap_err(),
        ConfigError::BadErgoExperts
    );
    assert_eq!(
        Config::parse_json(
            "{\"model_type\":\"ergo\",\"num_attention_heads\":64,\"num_key_value_heads\":6}"
        )
        .unwrap_err(),
        ConfigError::BadErgoHeads
    );
}

#[test]
fn ergo_is_synthetic_only_config_and_pair_admission_come_from_the_sample() {
    assert!(std::hint::black_box(SYNTHETIC_ONLY));
    assert_eq!(STATUS, "synthetic-only");
    let c = Config::parse_json(SYNTHETIC_SAMPLE).unwrap();
    assert_eq!(Config::default(), c);
    let gib: u64 = 1 << 30;
    assert_eq!(
        parallel::check_admission(c, &[512 * gib]).unwrap_err(),
        ParallelError::ErgoRequiresPair
    );
    assert!(parallel::check_admission(c, &[512 * gib, 256 * gib]).is_ok());
}

#[test]
fn mxfp4_layout_validation_accepts_valid_e2m1_e8m0_pairs_and_rejects_malformed_shapes() {
    let u8 = Dtype::U8;
    assert!(mxfp4::validate_expert_pair(
        TensorDesc { dtype: u8, shape: &[256, 4096, 4096] },
        TensorDesc { dtype: u8, shape: &[256, 4096, 256] },
        256,
        4096,
        8192,
    )
    .is_ok());
    assert_eq!(
        mxfp4::validate_expert_pair(
            TensorDesc { dtype: Dtype::Bf16, shape: &[256, 4096, 4096] },
            TensorDesc { dtype: u8, shape: &[256, 4096, 256] },
            256,
            4096,
            8192,
        )
        .unwrap_err(),
        LayoutError::BadMxfp4Dtype
    );
    assert_eq!(
        mxfp4::validate_expert_pair(
            TensorDesc { dtype: u8, shape: &[256, 4096, 4096] },
            TensorDesc { dtype: u8, shape: &[256, 4096, 128] },
            256,
            4096,
            8192,
        )
        .unwrap_err(),
        LayoutError::BadMxfp4ScaleShape
    );
    assert_eq!(
        mxfp4::validate_expert_pair(
            TensorDesc { dtype: u8, shape: &[256, 4096, 15] },
            TensorDesc { dtype: u8, shape: &[256, 4096, 1] },
            256,
            4096,
            30,
        )
        .unwrap_err(),
        LayoutError::BadMxfp4Dimension
    );
}

#[test]
fn mxfp4_row_arithmetic_prompt_chunk_verify_window_and_1_row_step_are_bit_identical() {
    let rows = 4;
    let cols = 64;
    let mut blocks = vec![0u8; rows * (cols / 2)];
    let mut scales = vec![0u8; rows * (cols / mxfp4::GROUP_SIZE)];
    let mut state: u64 = 5951;
    let mut next = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (state >> 33) as u32
    };
    for b in &mut blocks {
        *b = (next() & 0xff) as u8;
    }
    for s in &mut scales {
        *s = 125 + (next() % 5) as u8;
    }
    let mut x = vec![0.0f32; 8 * cols];
    for v in &mut x {
        *v = ((next() as f32 / u32::MAX as f32) - 0.5) * 2.0;
    }
    let mut prompt_out = vec![0.0f32; 8 * rows];
    mxfp4::matmul_rows(&x, &blocks, &scales, 8, rows, cols, &mut prompt_out).unwrap();
    let mut verify_out = vec![0.0f32; 4 * rows];
    mxfp4::matmul_rows(&x[2 * cols..6 * cols], &blocks, &scales, 4, rows, cols, &mut verify_out)
        .unwrap();
    for i in 0..8 {
        let mut single = vec![0.0f32; rows];
        mxfp4::matvec_row(&x[i * cols..][..cols], &blocks, &scales, rows, cols, &mut single)
            .unwrap();
        for r in 0..rows {
            assert_eq!(single[r].to_bits(), prompt_out[i * rows + r].to_bits());
            if (2..6).contains(&i) {
                assert_eq!(single[r].to_bits(), verify_out[(i - 2) * rows + r].to_bits());
            }
        }
    }
}

#[test]
fn ergo_176_80_pair_split_tiles_256_experts_in_5_dyadic_intervals_and_stays_0_ulp_split_invariant() {
    let cfg = Config::default();
    let plan = PairPlan::init(cfg, [11, 5]).unwrap();
    assert_eq!(plan.ranks[0].experts, Range { begin: 0, end: 176 });
    assert_eq!(plan.ranks[1].experts, Range { begin: 176, end: 256 });
    assert_eq!(plan.ranks[0].q_heads, Range { begin: 0, end: 32 });
    assert_eq!(plan.ranks[1].q_heads, Range { begin: 32, end: 64 });
    assert_eq!(plan.ranks[0].kv_heads, Range { begin: 0, end: 4 });
    assert_eq!(plan.ranks[1].kv_heads, Range { begin: 4, end: 8 });
    assert_eq!(plan.total_expert_intervals(), 5);

    let experts = 256usize;
    let width = 16usize;
    let mut backing = vec![vec![0.0f32; width]; experts];
    let active: [(usize, f32); 8] = [
        (3, 16777216.0),
        (41, 1.75),
        (127, -0.375),
        (175, -16777216.0),
        (176, 0.125),
        (191, 2.5),
        (210, -1.25),
        (254, 0.0625),
    ];
    for (id, scale) in active {
        for (c, cell) in backing[id].iter_mut().enumerate() {
            *cell = scale * if id == 3 || id == 175 { 1.0 } else { (c + 1) as f32 };
        }
    }
    let slices: Vec<&[f32]> = backing.iter().map(Vec::as_slice).collect();
    let mut ref_solo = [0.0f32; 16];
    parallel::reduce_experts_canonical(experts as u32, &slices, &[1], &mut ref_solo).unwrap();
    for ws in [&[11u64, 5][..], &[1, 1], &[3, 1], &[3, 2, 2, 1]] {
        let mut got = [0.0f32; 16];
        parallel::reduce_experts_canonical(experts as u32, &slices, ws, &mut got).unwrap();
        for (want, got) in ref_solo.iter().zip(got.iter()) {
            assert_eq!(want.to_bits(), got.to_bits());
        }
    }
    let mut naive_176 = [0.0f32; 16];
    let mut naive_128 = [0.0f32; 16];
    for c in 0..width {
        let a0: f32 = backing[..176].iter().map(|row| row[c]).sum();
        let a1: f32 = backing[176..256].iter().map(|row| row[c]).sum();
        naive_176[c] = a0 + a1;
        let b0: f32 = backing[..128].iter().map(|row| row[c]).sum();
        let b1: f32 = backing[128..256].iter().map(|row| row[c]).sum();
        naive_128[c] = b0 + b1;
    }
    let diffs = naive_176
        .iter()
        .zip(naive_128.iter())
        .filter(|(x, y)| x.to_bits() != y.to_bits())
        .count();
    assert!(diffs > 0);
}

#[test]
fn ergo_admission_single_512_gib_mac_refuses_by_name_512_plus_256_gib_pair_fits() {
    let gib: u64 = 1 << 30;
    let cfg = Config::default();
    assert_eq!(
        parallel::check_admission(cfg, &[512 * gib]).unwrap_err(),
        ParallelError::ErgoRequiresPair
    );
    assert_eq!(
        parallel::check_admission(cfg, &[256 * gib, 256 * gib]).unwrap_err(),
        ParallelError::InsufficientPairMemory
    );
    assert!(parallel::check_admission(cfg, &[512 * gib, 256 * gib]).is_ok());
}

/// Port-added: the canonical tiling guard refuses gaps, overlaps, misaligned and empty intervals.
#[test]
fn port_added_ergo_reduce_refuses_a_gap_and_an_empty_expert_split_is_refused() {
    let cfg = Config::default();
    assert_eq!(
        PairPlan::init(cfg, [1, 0]).unwrap_err(),
        ParallelError::BadErgoPairWeights
    );
    let outputs = vec![&[0.0f32][..]; 4];
    let mut out = [0.0f32; 1];
    assert_eq!(
        parallel::reduce_experts_canonical(3, &outputs[..3], &[1], &mut out).unwrap_err(),
        ParallelError::BadErgoExperts
    );
    // canonical tiling over 4 experts rejects the non-power-of-two split weights [3, 1] only if
    // shares are empty: 3/1 splits 4 as 3 + 1, whose covers [0,2) + [2,4) are valid.
    assert!(parallel::reduce_experts_canonical(4, &outputs, &[3, 1], &mut out).is_ok());
}
