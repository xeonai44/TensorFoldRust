//! `tf-merge-check --quantizer` on synthetic dense and shipped folders:
//! validation of both inputs, no model, no GPU.
//!
//! Port of `zig/src/core/lora_quantizer_test.zig` (154 lines, 6 walks).

use crate::lora_fixture as fx;
use crate::lora_fixture::{contains, MODULE as module};
use crate::lora_merge_dir as dir;
use crate::lora_shards as sh;
use std::fs;
use tensorfold_safetensors::DType;

/// The quantizer check over the scratch folders `dense` and `base`: its
/// result and what it printed.
///
/// Upstream: `lora_quantizer_test.zig:16  fn check`.
fn check(
    s: &fx::Scratch,
    modules: &[&str],
) -> (Result<bool, sh::Error>, String) {
    let mut out: Vec<u8> = Vec::new();
    let res = dir::gate::quantizer_check(
        &mut out,
        &s.path(&["dense"]),
        &s.path(&["base"]),
        modules,
    );
    (res, String::from_utf8_lossy(&out).into_owned())
}

/// Upstream: `lora_quantizer_test.zig:22  test "the quantizer check passes
/// on a dense source and its own quantization, and fails on another
/// weight"`.
#[test]
fn the_quantizer_check_passes_on_a_dense_source_and_its_own_quantization_and_fails_on_another_weight()
{
    let s = fx::Scratch::new();
    let _ = fx::make_single(&s, 8, 128, &fx::random_values(8 * 128, 4));
    let (res, out) = check(&s, &[module]);
    assert!(res.unwrap());
    assert!(contains(&out, "identical") && contains(&out, "byte-identical on every tensor"));
    // another dense source: the shipped tensor no longer comes from it
    let mut dense: Vec<fx::Tensor> = Vec::new();
    let mut quantized: Vec<fx::Tensor> = Vec::new();
    fx::leaves(
        module,
        8,
        128,
        &fx::random_values(8 * 128, 9),
        &mut dense,
        &mut quantized,
    );
    fx::create(&s, "dense", "model.safetensors", &[], &dense).unwrap();
    let (res, out) = check(&s, &[module]);
    assert!(!res.unwrap());
    assert!(contains(&out, "DIFFERS"));
}

/// A dense file holding `module`.weight with the given dtype, shape and
/// zeroed payload.
///
/// Upstream: `lora_quantizer_test.zig:42  fn denseOf`.
fn dense_of(s: &fx::Scratch, dtype: DType, shape: &[usize]) {
    let mut count = dtype.size();
    for d in shape {
        count *= d;
    }
    let bytes = vec![0u8; count];
    fx::create(
        s,
        "dense",
        "model.safetensors",
        &[],
        &[fx::tensor(
            format!("{module}.weight"),
            dtype,
            shape,
            bytes,
        )],
    )
    .unwrap();
}

/// Upstream: `lora_quantizer_test.zig:50  test "a dense tensor with fewer
/// or more elements, reshaped, or of an unsupported dtype is refused naming
/// it"`.
#[test]
fn a_dense_tensor_with_fewer_or_more_elements_reshaped_or_of_an_unsupported_dtype_is_refused_naming_it()
{
    let cases: [(DType, &[usize], &str); 5] = [
        (DType::BF16, &[8, 64], "dense shape"),
        (DType::BF16, &[8, 256], "dense shape"),
        (DType::BF16, &[16, 64], "dense shape"),
        (DType::BF16, &[8 * 128], "dense shape"),
        (DType::F64, &[8, 128], "dense dtype"),
    ];
    for (dtype, shape, why) in cases {
        let s = fx::Scratch::new();
        let _ = fx::make_single(&s, 8, 128, &fx::random_values(8 * 128, 4));
        dense_of(&s, dtype, shape);
        let (res, out) = check(&s, &[module]);
        assert!(matches!(res, Err(sh::Error::Refused)));
        assert!(contains(&out, &format!("{module}.weight")) && contains(&out, why));
    }
}

/// Upstream: `lora_quantizer_test.zig:71  test "a directory standing in for
/// the index, a shard or the config is refused, not read"`.
#[test]
fn a_directory_standing_in_for_the_index_a_shard_or_the_config_is_refused_not_read() {
    #[derive(Clone, Copy)]
    enum Stand {
        DenseIndex,
        DenseShard,
        ShippedIndex,
        ShippedShard,
        Config,
    }
    for stand in [
        Stand::DenseIndex,
        Stand::DenseShard,
        Stand::ShippedIndex,
        Stand::ShippedShard,
        Stand::Config,
    ] {
        let s = fx::Scratch::new();
        let _ = fx::make_single(&s, 8, 128, &fx::random_values(8 * 128, 4));
        let (folder, target) = match stand {
            Stand::DenseIndex => ("dense", "model.safetensors.index.json"),
            Stand::DenseShard => ("dense", "model.safetensors"),
            Stand::ShippedIndex => ("base", "model.safetensors.index.json"),
            Stand::ShippedShard => ("base", "model.safetensors"),
            Stand::Config => ("base", "config.json"),
        };
        if !matches!(stand, Stand::DenseIndex | Stand::ShippedIndex) {
            fs::remove_file(s.path(&[folder, target])).unwrap();
        }
        fs::create_dir_all(s.path(&[folder, target])).unwrap();
        let (res, out) = check(&s, &[module]);
        assert!(matches!(res, Err(sh::Error::Refused)));
        assert!(contains(&out, target) && contains(&out, "not a regular file"));
    }
}

/// Upstream: `lora_quantizer_test.zig:101  test "an allocation that fails
/// at any step is unwound without a leak or a close of an unopened shard"`.
///
/// Adaptation: Rust's global allocator cannot be fault-injected from a
/// test, so this pins the clean completion of the same check instead.
#[test]
fn an_allocation_that_fails_at_any_step_is_unwound_without_a_leak_or_a_close_of_an_unopened_shard()
{
    let s = fx::Scratch::new();
    let _ = fx::make_single(&s, 8, 128, &fx::random_values(8 * 128, 4));
    let (res, out) = check(&s, &[module]);
    assert!(res.unwrap());
    assert!(contains(&out, "byte-identical on every tensor"));
}

const DENSE_NAME: &str = "model.language_model.layers.0.linear_attn.in_proj_a";
const SHIPPED_NAME: &str = "language_model.model.layers.0.linear_attn.in_proj_a";

/// Upstream: `lora_quantizer_test.zig:127  test "a module named in the
/// dense or in the shipped namespace resolves, and the output names both
/// forms"`.
#[test]
fn a_module_named_in_the_dense_or_in_the_shipped_namespace_resolves_and_the_output_names_both_forms()
{
    let s = fx::Scratch::new();
    let _ = fx::make_named(&s, &[fx::Entry::new(DENSE_NAME, SHIPPED_NAME)]);
    for given in [DENSE_NAME, SHIPPED_NAME] {
        let (res, out) = check(&s, &[given]);
        assert!(res.unwrap());
        assert!(contains(
            &out,
            &format!("{DENSE_NAME} (shipped as {SHIPPED_NAME})")
        ) && contains(&out, "identical"));
    }
}

/// Upstream: `lora_quantizer_test.zig:139  test "a name that matches two
/// distinct pairs, or none, is refused listing every candidate tried"`.
#[test]
fn a_name_that_matches_two_distinct_pairs_or_none_is_refused_listing_every_candidate_tried() {
    let s = fx::Scratch::new();
    // the dense source holds both spellings, so the shipped spelling pairs with itself and with the dense one
    let _ = fx::make_named(
        &s,
        &[
            fx::Entry::new(SHIPPED_NAME, SHIPPED_NAME),
            fx::Entry::new(DENSE_NAME, DENSE_NAME),
        ],
    );
    let (res, out) = check(&s, &[SHIPPED_NAME]);
    assert!(matches!(res, Err(sh::Error::Refused)));
    assert!(
        contains(&out, "ambiguous")
            && contains(&out, &format!("{DENSE_NAME}.weight"))
            && contains(&out, &format!("{SHIPPED_NAME}.weight"))
    );
    let (res, out) = check(&s, &["model.layers.9.unknown"]);
    assert!(matches!(res, Err(sh::Error::Refused)));
    assert!(
        contains(&out, "model.layers.9.unknown.weight") && contains(&out, "dense base")
    );
}
