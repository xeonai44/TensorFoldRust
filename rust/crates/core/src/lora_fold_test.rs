//! `tensorfold merge`'s default, the fold onto the shipped scales: its
//! arithmetic, folders, gates, forms and groups.
//!
//! Port of `zig/src/core/lora_fold_test.zig` (238 lines, 11 walks).

use crate::affine4_host as host4;
use crate::lora_fixture as fx;
use crate::lora_fixture::{absent, contains, MODULE as module};
use crate::lora_merge as lm;
use crate::lora_merge_dir as dir;
use crate::lora_plan as lp;
use crate::lora_shards as sh;
use std::fs;
use tensorfold_safetensors::{DType, SafeTensors};

fn code_at(words: &[u32], i: usize) -> u32 {
    (words[i / 8] >> (4 * (i % 8))) & 0xf
}

/// Upstream: `lora_fold_test.zig:27  test "the fold moves each changed value
/// to its group's nearest code, on a negative scale, clamped at the ends"`.
#[test]
fn the_fold_moves_each_changed_value_to_its_groups_nearest_code_on_a_negative_scale_clamped_at_the_ends()
{
    for group in [32usize, 64, 128] {
        let mut a = vec![0.0f32; group];
        // on the grid 2 - 0.5 q: unchanged, 1.48 and 1.52 steps in, past each end, and exactly the last step
        for (c, d) in [0.0f32, -0.74, -0.76, 1.0, -10.0, -7.5].into_iter().enumerate() {
            a[c] = d;
        }
        let words = vec![0u32; group / 8];
        let scales = [host4::bf16_of(-0.5)];
        let biases = [host4::bf16_of(2.0)];
        let shipped: lm::View = lm::View {
            words: &words,
            scales: &scales,
            biases: &biases,
        };
        let l = lm::Lora {
            a: &a,
            b: &[1.0],
            r: 1,
            scale: 1.0,
        };
        let mut out = lm::alloc_quant(1, group, group).unwrap();
        let mut bad: usize = 0;
        lm::fold_shipped(group, 1, group, shipped, &l, &mut out, &mut bad).unwrap();
        for (c, want) in [0u32, 1, 2, 0, 15, 15].into_iter().enumerate() {
            assert_eq!(want, code_at(&out.words, c));
        }
        for c in 6..group {
            assert_eq!(0u32, code_at(&out.words, c));
        }
        assert_eq!(scales.as_slice(), out.scales.as_slice());
        assert_eq!(biases.as_slice(), out.biases.as_slice());
        assert_eq!(
            0usize,
            lm::off_grid(group, 1, group, shipped, &l, lm::view_of(&out)).unwrap()
        );
        out.words[0] ^= 0x30; // value 1 now decodes a step past its nearest
        assert_eq!(
            1usize,
            lm::off_grid(group, 1, group, shipped, &l, lm::view_of(&out)).unwrap()
        );
        out.words[0] ^= 0x30;
        out.scales[0] = host4::bf16_of(-0.25); // a moved table counts its whole group
        assert!(
            lm::off_grid(group, 1, group, shipped, &l, lm::view_of(&out)).unwrap() >= group
        );
    }
}

/// Upstream: `lora_fold_test.zig:59  test "the fold refuses a non-finite
/// shipped scale in a group it changes, naming the group, and leaves others
/// alone"`.
#[test]
fn the_fold_refuses_a_non_finite_shipped_scale_in_a_group_it_changes_naming_the_group_and_leaves_others_alone()
{
    let mut words = [0u32; 8];
    let scales = [host4::bf16_of(0.5), 0x7f80];
    let biases = [0u16, 0];
    let shipped: lm::View = lm::View {
        words: &mut words,
        scales: &scales,
        biases: &biases,
    };
    let mut a = [0.0f32; 64];
    a[40] = 1.0;
    let mut out = lm::alloc_quant(1, 64, 32).unwrap();
    let mut bad: usize = 0;
    {
        let l = lm::Lora {
            a: &a,
            b: &[1.0],
            r: 1,
            scale: 1.0,
        };
        assert!(matches!(
            lm::fold_shipped(32, 1, 64, shipped, &l, &mut out, &mut bad),
            Err(lm::Error::NonFinite)
        ));
    }
    assert_eq!(1usize, bad);
    a[40] = 0.0;
    a[3] = 1.0;
    let l = lm::Lora {
        a: &a,
        b: &[1.0],
        r: 1,
        scale: 1.0,
    };
    lm::fold_shipped(32, 1, 64, shipped, &l, &mut out, &mut bad).unwrap();
    assert_eq!(2u32, code_at(&out.words, 3));
}

/// Upstream: `lora_fold_test.zig:79  test "the default fold writes codes
/// only: tables and every other tensor and file as shipped, and its gates
/// pass"`.
#[test]
fn the_default_fold_writes_codes_only_tables_and_every_other_tensor_and_file_as_shipped_and_its_gates_pass()
{
    let s = fx::Scratch::new();
    let base = fx::make_base(&s, fx::BASE_CONFIG);
    let adapter = fx::make_adapter(
        &s,
        &fx::Adapter {
            specs: &[fx::Spec {
                value: Some(0.1),
                ..fx::Spec::default()
            }],
            ..fx::Adapter::default()
        },
    );
    let r = fx::fold(&s, &base, &adapter);
    assert_eq!(r.code, 0);
    assert!(contains(&r.out, "folded onto the shipped scales"));
    for f in [fx::FILES[0], fx::FILES[1], fx::FILES[3]] {
        assert_eq!(s.read("base", f), s.read("merged", f));
    }
    let a_bytes = fs::read(s.path(&["base", fx::SHARD_NAMES[0]])).unwrap();
    let b_bytes = fs::read(s.path(&["merged", fx::SHARD_NAMES[0]])).unwrap();
    let a = SafeTensors::parse(&a_bytes).unwrap();
    let b = SafeTensors::parse(&b_bytes).unwrap();
    for name in [
        format!("{module}.scales"),
        format!("{module}.biases"),
        "backbone.embeddings.weight".to_string(),
    ] {
        assert_eq!(a.get(&name).unwrap().data, b.get(&name).unwrap().data);
    }
    assert_ne!(
        a.get(&format!("{module}.weight")).unwrap().data,
        b.get(&format!("{module}.weight")).unwrap().data
    );
    let g = fx::fold_gates(&s, &base, &adapter);
    assert!(g.ok);
    assert!(contains(
        &g.out,
        "differ from OUT; codes off the nearest step of their group's shipped grid: 0"
    ));
}

/// Upstream: `lora_fold_test.zig:101  test "a zero adapter folds to every
/// shipped file byte for byte, and the fold's gates pass"`.
#[test]
fn a_zero_adapter_folds_to_every_shipped_file_byte_for_byte_and_the_folds_gates_pass() {
    let s = fx::Scratch::new();
    let base = fx::make_base(&s, fx::BASE_CONFIG);
    let adapter = fx::make_adapter(
        &s,
        &fx::Adapter {
            specs: &[fx::Spec {
                zero: true,
                ..fx::Spec::default()
            }],
            ..fx::Adapter::default()
        },
    );
    assert_eq!(fx::fold(&s, &base, &adapter).code, 0);
    for f in fx::FILES {
        assert_eq!(s.read("base", f), s.read("merged", f));
    }
    let g = fx::fold_gates(&s, &base, &adapter);
    assert!(g.ok && contains(&g.out, "zero effect: true"));
}

/// Upstream: `lora_fold_test.zig:114  test "a folded code off its nearest
/// step, or a moved scale, fails the fold's gates"`.
#[test]
fn a_folded_code_off_its_nearest_step_or_a_moved_scale_fails_the_folds_gates() {
    for table in [false, true] {
        let s = fx::Scratch::new();
        let base = fx::make_base(&s, fx::BASE_CONFIG);
        let adapter = fx::make_adapter(
            &s,
            &fx::Adapter {
                specs: &[fx::Spec {
                    value: Some(0.1),
                    ..fx::Spec::default()
                }],
                ..fx::Adapter::default()
            },
        );
        assert_eq!(fx::fold(&s, &base, &adapter).code, 0);
        let (mut shards, mut err_buf) = fx::shards_at(&s.path(&["merged"]));
        let j = lp::Job {
            module: module.to_string(),
            shipped: None,
            a: String::new(),
            b: String::new(),
            n: 8,
            k: 128,
            group: 64,
            dtype: DType::U32,
        };
        let mut q = sh::quant_of(&mut err_buf, &mut shards, &j).unwrap();
        let name = if table {
            format!("{module}.scales")
        } else {
            format!("{module}.weight")
        };
        if table {
            q.scales[3] ^= 1;
        } else {
            q.words[5] ^= 0x7 << 8;
        }
        let (dtype, shape, bytes) = if table {
            (
                DType::BF16,
                vec![8, 2],
                q.scales
                    .iter()
                    .flat_map(|x| x.to_le_bytes())
                    .collect::<Vec<u8>>(),
            )
        } else {
            (
                DType::U32,
                vec![8, 16],
                q.words
                    .iter()
                    .flat_map(|x| x.to_le_bytes())
                    .collect::<Vec<u8>>(),
            )
        };
        let edit = fx::Tensor {
            name,
            dtype,
            shape,
            bytes,
        };
        fx::overwrite(&s, "merged", std::slice::from_ref(&edit)).unwrap();
        let g = fx::fold_gates(&s, &base, &adapter);
        assert!(!g.ok);
        assert!(contains(
            &g.out,
            if table {
                "bytes outside the named tensors differ"
            } else {
                "1 differ from OUT"
            }
        ));
    }
}

/// Upstream: `lora_fold_test.zig:143  test "merge's forms: MODEL ADAPTER
/// OUT folds, DENSE ADAPTER OUT --quantize SHIPPED quantizes fresh, others
/// refused"`.
#[test]
fn merges_forms_model_adapter_out_folds_dense_adapter_out_quantize_shipped_quantizes_fresh_others_refused()
{
    let fold = dir::parse_args(&["m", "a", "o"]).unwrap();
    assert!(fold.dense.is_none());
    assert_eq!(fold.shipped, "m");
    assert_eq!(fold.adapter, "a");
    assert_eq!(fold.dest, "o");
    let fresh = dir::parse_args(&["d", "a", "o", "--quantize", "s"]).unwrap();
    assert_eq!(fresh.dense.as_deref(), Some("d"));
    assert_eq!(fresh.shipped, "s");
    assert_eq!(fresh.adapter, "a");
    assert_eq!(fresh.dest, "o");
    let rejected: [&[&str]; 6] = [
        &[],
        &["m", "a"],
        &["m", "a", "o", "x"],
        &["d", "a", "o", "--fold", "s"],
        &["d", "a", "o", "--quantize"],
        &["d", "a", "o", "--quantize", "s", "x"],
    ];
    for args in rejected {
        assert!(dir::parse_args(args).is_none());
    }
}

/// Upstream: `lora_fold_test.zig:158  test "a dense folder given as the
/// model to fold is refused before anything is written: it holds no
/// quantization"`.
#[test]
fn a_dense_folder_given_as_the_model_to_fold_is_refused_before_anything_is_written_it_holds_no_quantization()
{
    let s = fx::Scratch::new();
    let _ = fx::make_base(&s, fx::BASE_CONFIG);
    let adapter = fx::make_adapter(&s, &fx::Adapter::default());
    let r = fx::fold(&s, &s.path(&["dense"]), &adapter);
    assert_eq!(r.code, 1);
    assert!(contains(&r.err, "config.json"));
    assert!(absent(&s, "merged"));
}

/// Upstream: `lora_fold_test.zig:170  test "groups other than 32, 64 and
/// 128 are refused before anything is written, folded or quantized
/// fresh"`.
#[test]
fn groups_other_than_32_64_and_128_are_refused_before_anything_is_written_folded_or_quantized_fresh()
{
    let configs = [
        "{\"quantization\":{\"group_size\":256,\"bits\":4}}".to_string(),
        "{\"quantization\":{\"group_size\":16,\"bits\":4}}".to_string(),
        format!(
            "{{\"quantization\":{{\"group_size\":64,\"bits\":4,\"{module}\":{{\"group_size\":256,\"bits\":4}}}}}}"
        ),
    ];
    for (i, cfg) in configs.iter().enumerate() {
        for fresh in [false, true] {
            let s = fx::Scratch::new();
            let base = fx::make_base(&s, cfg);
            let adapter = fx::make_adapter(&s, &fx::Adapter::default());
            let r = if fresh {
                fx::merge(&s, &base, &adapter)
            } else {
                fx::fold(&s, &base, &adapter)
            };
            assert_eq!(r.code, 1);
            assert!(contains(
                &r.err,
                if i < 2 { "not MLX affine" } else { module }
            ));
            assert!(absent(&s, "merged"));
        }
    }
}

const HF: &str = "model.language_model.layers.0.linear_attn.out_proj";
const MLX: &str = "language_model.model.layers.0.linear_attn.out_proj";

/// Upstream: `lora_fold_test.zig:192  test "the fold finds a module named
/// in either namespace under the checkpoint's own spelling"`.
#[test]
fn the_fold_finds_a_module_named_in_either_namespace_under_the_checkpoints_own_spelling() {
    for (adapter_name, checkpoint_name) in [(HF, MLX), (MLX, HF)] {
        // the adapter's name, then the checkpoint's
        let s = fx::Scratch::new();
        let base = fx::make_named(&s, &[fx::Entry::new(checkpoint_name, checkpoint_name)]);
        let adapter = fx::make_adapter(
            &s,
            &fx::Adapter {
                specs: &[fx::Spec {
                    module: adapter_name,
                    value: Some(0.1),
                    ..fx::Spec::default()
                }],
                ..fx::Adapter::default()
            },
        );
        let r = fx::fold(&s, &base, &adapter);
        assert_eq!(r.code, 0);
        assert!(fx::fold_gates(&s, &base, &adapter).ok);
        let a_bytes = fs::read(s.path(&["base", "model.safetensors"])).unwrap();
        let b_bytes = fs::read(s.path(&["merged", "model.safetensors"])).unwrap();
        let a = SafeTensors::parse(&a_bytes).unwrap();
        let b = SafeTensors::parse(&b_bytes).unwrap();
        let weight = format!("{checkpoint_name}.weight");
        assert_ne!(a.get(&weight).unwrap().data, b.get(&weight).unwrap().data);
    }
}

/// Upstream: `lora_fold_test.zig:212  test "the fold refuses a module whose
/// two spellings the checkpoint both stores, naming both"`.
#[test]
fn the_fold_refuses_a_module_whose_two_spellings_the_checkpoint_both_stores_naming_both() {
    let s = fx::Scratch::new();
    let base = fx::make_named(
        &s,
        &[fx::Entry::new(HF, HF), fx::Entry::new(MLX, MLX)],
    );
    for name in [HF, MLX] {
        let adapter = fx::make_adapter(
            &s,
            &fx::Adapter {
                specs: &[fx::Spec {
                    module: name,
                    ..fx::Spec::default()
                }],
                ..fx::Adapter::default()
            },
        );
        let r = fx::fold(&s, &base, &adapter);
        assert_eq!(r.code, 1);
        assert!(
            contains(&r.err, "ambiguous")
                && contains(&r.err, &format!("{HF}.weight"))
                && contains(&r.err, &format!("{MLX}.weight"))
        );
        assert!(absent(&s, "merged"));
    }
}

/// Upstream: `lora_fold_test.zig:226  test "two adapter modules that
/// resolve to one projection are refused before anything is written, in
/// both modes"`.
#[test]
fn two_adapter_modules_that_resolve_to_one_projection_are_refused_before_anything_is_written_in_both_modes()
{
    for fresh in [false, true] {
        let s = fx::Scratch::new();
        let base = fx::make_named(&s, &[fx::Entry::new(HF, MLX)]);
        let adapter = fx::make_adapter(
            &s,
            &fx::Adapter {
                specs: &[
                    fx::Spec {
                        module: HF,
                        ..fx::Spec::default()
                    },
                    fx::Spec {
                        module: MLX,
                        ..fx::Spec::default()
                    },
                ],
                ..fx::Adapter::default()
            },
        );
        let r = if fresh {
            fx::merge(&s, &base, &adapter)
        } else {
            fx::fold(&s, &base, &adapter)
        };
        assert_eq!(r.code, 1);
        assert!(
            contains(&r.err, "one adapter module a projection")
                && contains(&r.err, HF)
                && contains(&r.err, MLX)
        );
        assert!(absent(&s, "merged"));
    }
}
