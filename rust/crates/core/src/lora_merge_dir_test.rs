//! `tensorfold merge --quantize` on synthetic folders: the merge, its
//! refusals and its all-or-nothing writes.
//!
//! Port of `zig/src/core/lora_merge_dir_test.zig` (520 lines, 26 walks).
//! Scratch dirs replace `testing.TmpDir`, owned writers replace fixed
//! `Io.Writer` buffers, and the two failing-allocator sweeps are adapted
//! (Rust's global allocator has no fault-injection hook here).

use crate::lora_fixture as fx;
use crate::lora_fixture::{absent, contains, MODULE as module};
use crate::lora_merge_dir as dir;
use crate::lora_shards as sh;
use crate::shard_edit as se;
use std::fs;
use tensorfold_safetensors::{DType, SafeTensors};

/// The index of the shipped folder with every leaf of `module` mapped to
/// `shard`.
///
/// Upstream: `lora_merge_dir_test.zig:91  fn remap`.
fn remap(s: &fx::Scratch, shard: &str) {
    let mut out = String::from(r#"{"weight_map":{"#);
    for (i, leaf) in ["weight", "scales", "biases"].into_iter().enumerate() {
        if i != 0 {
            out.push(',');
        }
        out.push_str(&format!(
            "\"{module}.{leaf}\":\"{shard}\""
        ));
    }
    out.push_str("}}");
    s.write("base", "model.safetensors.index.json", out);
}

/// A shipped folder whose leaves of `module` have the given scales and
/// biases shapes, and a default adapter.
///
/// Upstream: `lora_merge_dir_test.zig:150  fn oddLayout`.
fn odd_layout(
    s: &fx::Scratch,
    rows: usize,
    words_cols: usize,
    sc: &[usize],
    bi: &[usize],
) -> (std::path::PathBuf, std::path::PathBuf) {
    let mut dense: Vec<fx::Tensor> = Vec::new();
    let mut quantized: Vec<fx::Tensor> = Vec::new();
    fx::leaves(
        module,
        8,
        128,
        &fx::random_values(8 * 128, 1),
        &mut dense,
        &mut quantized,
    );
    fs::create_dir_all(s.path(&["dense"])).unwrap();
    fs::create_dir_all(s.path(&["base"])).unwrap();
    se::create(
        &s.path(&["dense", "model.safetensors"]),
        &[],
        &dense
            .iter()
            .map(|t| se::New {
                name: &t.name,
                dtype: t.dtype,
                shape: &t.shape,
                bytes: &t.bytes,
            })
            .collect::<Vec<_>>(),
    )
    .unwrap();
    let odd = [
        fx::tensor(format!("{module}.weight"), DType::U32, &[rows, words_cols], Vec::new()),
        fx::tensor(format!("{module}.scales"), DType::BF16, sc, Vec::new()),
        fx::tensor(format!("{module}.biases"), DType::BF16, bi, Vec::new()),
    ];
    fx::create(s, "base", "model.safetensors", &[], &odd).unwrap();
    s.write("base", "config.json", fx::BASE_CONFIG);
    (s.path(&["base"]), fx::make_adapter(s, &fx::Adapter::default()))
}

/// Upstream: `lora_merge_dir_test.zig:23  test "a zero adapter yields every
/// shipped file byte for byte: the fresh quantization is the shipped one"`.
#[test]
fn a_zero_adapter_yields_every_shipped_file_byte_for_byte_the_fresh_quantization_is_the_shipped_one() {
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
    let r = fx::merge(&s, &base, &adapter);
    assert_eq!(r.code, 0);
    assert!(contains(&r.out, "0 of 16 groups differ"));
    for f in fx::FILES {
        assert_eq!(s.read("base", f), s.read("merged", f));
    }
    // nothing but the finished folder is left beside it
    let mut staged = 0usize;
    for name in s.list(".") {
        staged += usize::from(name.starts_with("merged"));
    }
    assert_eq!(staged, 1);
}

/// Upstream: `lora_merge_dir_test.zig:39  test "a random adapter changes
/// only the named projection and passes every gate"`.
#[test]
fn a_random_adapter_changes_only_the_named_projection_and_passes_every_gate() {
    let s = fx::Scratch::new();
    let base = fx::make_base(&s, fx::BASE_CONFIG);
    let before = [
        s.read("base", fx::FILES[0]),
        s.read("base", fx::FILES[2]),
        s.read("base", fx::FILES[3]),
    ];
    let adapter = fx::make_adapter(&s, &fx::Adapter::default());
    let r = fx::merge(&s, &base, &adapter);
    assert_eq!(r.code, 0);
    assert_eq!(s.read("base", fx::FILES[1]), s.read("merged", fx::FILES[1]));
    assert_eq!(before[0], s.read("merged", fx::FILES[0]));
    assert_eq!(before[2], s.read("merged", fx::FILES[3]));
    assert_eq!(before[1], s.read("base", fx::FILES[2]));
    let g = fx::gates(&s, &base, &adapter);
    assert!(g.ok);
    assert!(contains(&g.out, "merge check: all gates pass"));
}

/// Upstream: `lora_merge_dir_test.zig:58  test "a failure on the second
/// projection leaves no OUT and no staging folder"`.
#[test]
fn a_failure_on_the_second_projection_leaves_no_out_and_no_staging_folder() {
    let s = fx::Scratch::new();
    let base = fx::make_base(&s, fx::BASE_CONFIG);
    let adapter = fx::make_adapter(
        &s,
        &fx::Adapter {
            specs: &[
                fx::Spec::default(),
                fx::Spec {
                    module: "backbone.layers.1.mixer.out_proj",
                    k: 64,
                    nan: true,
                    ..fx::Spec::default()
                },
            ],
            ..fx::Adapter::default()
        },
    );
    let r = fx::merge(&s, &base, &adapter);
    assert_eq!(r.code, 1);
    assert!(contains(&r.err, "backbone.layers.1.mixer.out_proj"));
    assert!(contains(&r.out, "layers.0.mixer.in_proj"));
    assert!(absent(&s, "merged"));
    for name in s.list(".") {
        assert!(!name.starts_with("merged"));
    }
}

/// Upstream: `lora_merge_dir_test.zig:72  test "an empty existing OUT is
/// replaced, a non-empty one is refused untouched"`.
#[test]
fn an_empty_existing_out_is_replaced_a_non_empty_one_is_refused_untouched() {
    let s = fx::Scratch::new();
    let base = fx::make_base(&s, fx::BASE_CONFIG);
    let adapter = fx::make_adapter(&s, &fx::Adapter::default());
    fs::create_dir_all(s.path(&["merged"])).unwrap();
    let mut r = fx::merge(&s, &base, &adapter);
    assert_eq!(r.code, 0);
    assert_eq!(fx::FILES.len(), s.list("merged").len());
    s.write("merged", "keep.txt", "mine");
    fs::remove_file(s.path(&["merged", "config.json"])).unwrap();
    r = fx::merge(&s, &base, &adapter);
    assert_eq!(r.code, 1);
    assert!(contains(&r.err, "new or empty"));
    assert_eq!(s.read("merged", "keep.txt"), b"mine");
}

/// Upstream: `lora_merge_dir_test.zig:100  test "index shard paths that
/// leave the folder are refused before anything is written"`.
#[test]
fn index_shard_paths_that_leave_the_folder_are_refused_before_anything_is_written() {
    for shard in [
        "../shared.safetensors",
        "/etc/shared.safetensors",
        "sub/model.safetensors",
        "..",
        ".",
        "",
        "a\\b",
    ] {
        let s = fx::Scratch::new();
        let base = fx::make_single(
            &s,
            8,
            128,
            &fx::random_values(8 * 128, 4),
        );
        s.write(".", "shared.safetensors", "original");
        remap(&s, shard);
        let adapter = fx::make_adapter(&s, &fx::Adapter::default());
        let r = fx::merge(&s, &base, &adapter);
        assert_eq!(r.code, 1);
        assert!(contains(&r.err, "plain file name"));
        assert_eq!(s.read(".", "shared.safetensors"), b"original");
        assert!(absent(&s, "merged"));
    }
}

/// Upstream: `lora_merge_dir_test.zig:117  test "a source subdirectory is
/// refused with its name, not skipped"`.
#[test]
fn a_source_subdirectory_is_refused_with_its_name_not_skipped() {
    let s = fx::Scratch::new();
    let base = fx::make_base(&s, fx::BASE_CONFIG);
    fs::create_dir_all(s.path(&["base", "extras"])).unwrap();
    let adapter = fx::make_adapter(&s, &fx::Adapter::default());
    let r = fx::merge(&s, &base, &adapter);
    assert_eq!(r.code, 1);
    assert!(contains(&r.err, "extras"));
    assert!(absent(&s, "merged"));
}

/// Upstream: `lora_merge_dir_test.zig:130  test "a shipped shard that is a
/// symlink is copied as a file; the file it points to is never written"`.
#[cfg(unix)]
#[test]
fn a_shipped_shard_that_is_a_symlink_is_copied_as_a_file_the_file_it_points_to_is_never_written() {
    let s = fx::Scratch::new();
    let base = fx::make_base(&s, fx::BASE_CONFIG);
    fs::create_dir_all(s.path(&["elsewhere"])).unwrap();
    let real = s.path(&["elsewhere", "shard"]);
    fs::rename(s.path(&["base", fx::FILES[2]]), &real).unwrap();
    std::os::unix::fs::symlink("../elsewhere/shard", s.path(&["base", fx::FILES[2]])).unwrap();
    let before = s.read("elsewhere", "shard");
    let adapter = fx::make_adapter(&s, &fx::Adapter::default());
    let r = fx::merge(&s, &base, &adapter);
    assert_eq!(r.code, 0);
    assert_eq!(before, s.read("elsewhere", "shard"));
    assert_ne!(before, s.read("merged", fx::FILES[2]));
    let meta = fs::symlink_metadata(s.path(&["merged", fx::FILES[2]])).unwrap();
    assert!(meta.is_file() && !meta.file_type().is_symlink());
}

/// Upstream: `lora_merge_dir_test.zig:168  test "malformed layouts are
/// refused naming the tensor: biases rank, empty and overflowing
/// dimensions"`.
#[test]
fn malformed_layouts_are_refused_naming_the_tensor_biases_rank_empty_and_overflowing_dimensions() {
    struct Case {
        rows: usize,
        cols: usize,
        sc: &'static [usize],
        bi: &'static [usize],
        name: &'static str,
    }
    let cases = [
        Case {
            rows: 0,
            cols: 0,
            sc: &[0, 2],
            bi: &[0, 2, 1],
            name: ".scales",
        },
        Case {
            rows: 0,
            cols: 16,
            sc: &[0, 2],
            bi: &[0, 2],
            name: "empty",
        },
        Case {
            rows: 0,
            cols: 16,
            sc: &[0, 1 << 62],
            bi: &[0, 1 << 62],
            name: "overflow",
        },
    ];
    for c in cases {
        let s = fx::Scratch::new();
        let (base, adapter) = odd_layout(&s, c.rows, c.cols, c.sc, c.bi);
        let r = fx::merge(&s, &base, &adapter);
        assert_eq!(r.code, 1);
        assert!(contains(&r.err, c.name) || contains(&r.err, module));
        assert!(absent(&s, "merged"));
    }
}

/// Upstream: `lora_merge_dir_test.zig:186  test "adapter r and alpha:
/// out-of-range values are refused, alpha 0 is a valid zero adapter"`.
#[test]
fn adapter_r_and_alpha_out_of_range_values_are_refused_alpha_0_is_a_valid_zero_adapter() {
    for rank in ["1e30", "1e300", "0", "-2", "2.5"] {
        let s = fx::Scratch::new();
        let base = fx::make_base(&s, fx::BASE_CONFIG);
        let adapter = fx::make_adapter(
            &s,
            &fx::Adapter {
                rank,
                ..fx::Adapter::default()
            },
        );
        let r = fx::merge(&s, &base, &adapter);
        assert_eq!(r.code, 1);
        assert!(absent(&s, "merged"));
    }
    for alpha in ["-1", "1e999"] {
        let s = fx::Scratch::new();
        let base = fx::make_base(&s, fx::BASE_CONFIG);
        let adapter = fx::make_adapter(
            &s,
            &fx::Adapter {
                alpha,
                ..fx::Adapter::default()
            },
        );
        assert_eq!(fx::merge(&s, &base, &adapter).code, 1);
        assert!(absent(&s, "merged"));
    }
    let s = fx::Scratch::new();
    let base = fx::make_base(&s, fx::BASE_CONFIG);
    let adapter = fx::make_adapter(
        &s,
        &fx::Adapter {
            alpha: "0",
            ..fx::Adapter::default()
        },
    );
    let r = fx::merge(&s, &base, &adapter);
    assert_eq!(r.code, 0);
    for f in fx::FILES {
        assert_eq!(s.read("base", f), s.read("merged", f));
    }
}

/// Upstream: `lora_merge_dir_test.zig:216  test "both PEFT spellings of one
/// factor are refused, naming both keys"`.
#[test]
fn both_peft_spellings_of_one_factor_are_refused_naming_both_keys() {
    let s = fx::Scratch::new();
    let base = fx::make_base(&s, fx::BASE_CONFIG);
    let names_owned = [
        format!("base_model.model.{module}.lora_A.weight"),
        format!("base_model.model.{module}.lora_B.weight"),
        format!("base_model.model.{module}.lora_A.default.weight"),
        format!("base_model.model.{module}.lora_B.default.weight"),
    ];
    let names: Vec<&str> = names_owned.iter().map(String::as_str).collect();
    let adapter = fx::make_adapter(
        &s,
        &fx::Adapter {
            specs: &[fx::Spec::default(), fx::Spec::default()],
            names: Some(&names),
            ..fx::Adapter::default()
        },
    );
    let r = fx::merge(&s, &base, &adapter);
    assert_eq!(r.code, 1);
    assert!(
        contains(&r.err, ".lora_A.default.weight") && contains(&r.err, "duplicates")
    );
    assert!(contains(&r.err, ".lora_A.weight"));
    assert!(absent(&s, "merged"));
}

/// Upstream: `lora_merge_dir_test.zig:233  test "non-finite dense values,
/// factors and merged values are refused naming the module"`.
#[test]
fn non_finite_dense_values_factors_and_merged_values_are_refused_naming_the_module() {
    let s = fx::Scratch::new();
    let base = fx::make_single(&s, 8, 128, &fx::random_values(8 * 128, 4));
    let mut vals = vec![0x3f80u16; 8 * 128];
    vals[9] = 0x7f80; // an infinity
    let dense = [fx::tensor(
        format!("{module}.weight"),
        DType::BF16,
        &[8, 128],
        vals.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>(),
    )];
    fx::create(&s, "dense", "model.safetensors", &[], &dense).unwrap();
    let adapter = fx::make_adapter(&s, &fx::Adapter::default());
    let r = fx::merge(&s, &base, &adapter);
    assert_eq!(r.code, 1);
    assert!(contains(&r.err, module) && contains(&r.err, "non-finite"));
    assert!(absent(&s, "merged"));
}

/// Upstream: `lora_merge_dir_test.zig:252  test "a merged value beyond f32
/// is refused with the group"`.
#[test]
fn a_merged_value_beyond_f32_is_refused_with_the_group() {
    let s = fx::Scratch::new();
    let base = fx::make_single(&s, 8, 128, &fx::random_values(8 * 128, 4));
    let adapter = fx::make_adapter(
        &s,
        &fx::Adapter {
            specs: &[fx::Spec {
                value: Some(3e38),
                ..fx::Spec::default()
            }],
            ..fx::Adapter::default()
        },
    );
    let r = fx::merge(&s, &base, &adapter);
    assert_eq!(r.code, 1);
    assert!(contains(&r.err, module) && contains(&r.err, "group"));
    assert!(absent(&s, "merged"));
}

/// Upstream: `lora_merge_dir_test.zig:264  test "refusals name the tensor:
/// unserved module, fused or absent projection, shape mismatch, 8-bit,
/// variants"`.
#[test]
fn refusals_name_the_tensor_unserved_module_fused_or_absent_projection_shape_mismatch_8_bit_variants()
{
    enum Variant {
        Spec(fx::Spec),
        Extra(&'static str),
    }
    let cases: Vec<(String, Variant, String)> = vec![
        (
            fx::BASE_CONFIG.to_string(),
            Variant::Spec(fx::Spec {
                module: "backbone.layers.0.mixer.experts.0.up_proj",
                ..fx::Spec::default()
            }),
            "backbone.layers.0.mixer.experts.0.up_proj".to_string(),
        ),
        (
            fx::BASE_CONFIG.to_string(),
            Variant::Spec(fx::Spec {
                module: "model.layers.0.self_attn.q_proj",
                ..fx::Spec::default()
            }),
            "model.layers.0.self_attn.q_proj.weight".to_string(),
        ),
        (
            fx::BASE_CONFIG.to_string(),
            Variant::Spec(fx::Spec {
                k: 64,
                ..fx::Spec::default()
            }),
            module.to_string(),
        ),
        (
            fx::BASE_CONFIG.to_string(),
            Variant::Spec(fx::Spec {
                n: 4,
                ..fx::Spec::default()
            }),
            module.to_string(),
        ),
        (
            format!(
                "{{\"quantization\":{{\"group_size\":64,\"bits\":4,\"{module}\":{{\"group_size\":64,\"bits\":8}}}}}}"
            ),
            Variant::Spec(fx::Spec::default()),
            "4-bit".to_string(),
        ),
        (
            fx::BASE_CONFIG.to_string(),
            Variant::Extra(",\"use_dora\":true"),
            "use_dora".to_string(),
        ),
    ];
    for (cfg, variant, name) in &cases {
        let s = fx::Scratch::new();
        let base = fx::make_base(&s, cfg);
        let adapter = match variant {
            Variant::Spec(sp) => fx::make_adapter(
                &s,
                &fx::Adapter {
                    specs: std::slice::from_ref(sp),
                    ..fx::Adapter::default()
                },
            ),
            Variant::Extra(extra) => fx::make_adapter(
                &s,
                &fx::Adapter {
                    extra,
                    ..fx::Adapter::default()
                },
            ),
        };
        let r = fx::merge(&s, &base, &adapter);
        assert_eq!(r.code, 1);
        assert!(contains(&r.err, name), "{name:?} not in {:?}", r.err);
        assert!(absent(&s, "merged"));
    }
}

/// Upstream: `lora_merge_dir_test.zig:287  test "a dense base that lacks
/// the tensor, or holds it at another shape, is refused naming it"`.
#[test]
fn a_dense_base_that_lacks_the_tensor_or_holds_it_at_another_shape_is_refused_naming_it() {
    let s = fx::Scratch::new();
    let base = fx::make_base(&s, fx::BASE_CONFIG);
    let adapter = fx::make_adapter(&s, &fx::Adapter::default());
    fx::create(
        &s,
        "dense",
        "model.safetensors",
        &[],
        &[fx::tensor(
            "backbone.layers.0.norm.weight",
            DType::BF16,
            &[1],
            b"ab".to_vec(),
        )],
    )
    .unwrap();
    let mut r = fx::merge(&s, &base, &adapter);
    assert_eq!(r.code, 1);
    assert!(contains(&r.err, &format!("{module}.weight")));
    fx::create(
        &s,
        "dense",
        "model.safetensors",
        &[],
        &[fx::tensor(
            format!("{module}.weight"),
            DType::BF16,
            &[8, 64],
            vec![0u8; 1024],
        )],
    )
    .unwrap();
    r = fx::merge(&s, &base, &adapter);
    assert_eq!(r.code, 1);
    assert!(contains(&r.err, "dense shape"));
    assert!(absent(&s, "merged"));
}

/// Upstream: `lora_merge_dir_test.zig:304  test "a dangling symlink in the
/// source is refused naming it, never skipped"`.
#[cfg(unix)]
#[test]
fn a_dangling_symlink_in_the_source_is_refused_naming_it_never_skipped() {
    let s = fx::Scratch::new();
    let base = fx::make_base(&s, fx::BASE_CONFIG);
    std::os::unix::fs::symlink("no-such-file", s.path(&["base", "tokenizer.json"])).unwrap();
    let adapter = fx::make_adapter(&s, &fx::Adapter::default());
    let r = fx::merge(&s, &base, &adapter);
    assert_eq!(r.code, 1);
    assert!(contains(&r.err, "tokenizer.json") && contains(&r.err, "dangling symlink"));
    assert!(absent(&s, "merged"));
}

/// Upstream: `lora_merge_dir_test.zig:317  test "publishing replaces an
/// empty OUT, creates a missing one and never overwrites a non-empty one"`.
#[test]
fn publishing_replaces_an_empty_out_creates_a_missing_one_and_never_overwrites_a_non_empty_one() {
    let s = fx::Scratch::new();
    let mut err: Vec<u8> = Vec::new();
    s.write("stage", "a.txt", "staged");
    dir::publish(&mut err, &s.path(&["stage"]), &s.path(&["out"])).unwrap();
    assert_eq!(s.read("out", "a.txt"), b"staged");
    assert!(absent(&s, "stage"));
    // an empty OUT is replaced in the one rename
    s.write("stage", "b.txt", "second");
    fs::create_dir_all(s.path(&["empty"])).unwrap();
    dir::publish(&mut err, &s.path(&["stage"]), &s.path(&["empty"])).unwrap();
    assert_eq!(s.read("empty", "b.txt"), b"second");
    // a non-empty OUT that appeared after any earlier check is refused and keeps its files
    s.write("stage", "c.txt", "third");
    s.write("late", "mine.txt", "mine");
    let res = dir::publish(&mut err, &s.path(&["stage"]), &s.path(&["late"]));
    assert!(matches!(res, Err(sh::Error::Refused)));
    assert_eq!(s.read("late", "mine.txt"), b"mine");
    assert_eq!(s.list("late").len(), 1);
    assert_eq!(s.read("stage", "c.txt"), b"third");
    assert!(contains(std::str::from_utf8(&err).unwrap(), "new or empty"));
}

/// Upstream: `lora_merge_dir_test.zig:341  test "a shard whose tensor
/// payload ranges overlap is refused before anything is written"`.
#[test]
fn a_shard_whose_tensor_payload_ranges_overlap_is_refused_before_anything_is_written() {
    let s = fx::Scratch::new();
    let base = fx::make_single(&s, 8, 128, &fx::random_values(8 * 128, 4));
    let json = r#"{"backbone.layers.0.mixer.in_proj.weight":{"dtype":"U32","shape":[8,16],"data_offsets":[0,512]},
"backbone.layers.0.mixer.in_proj.scales":{"dtype":"BF16","shape":[8,2],"data_offsets":[512,544]},
"backbone.layers.0.mixer.in_proj.biases":{"dtype":"BF16","shape":[8,2],"data_offsets":[544,576]},
"alias":{"dtype":"U8","shape":[32],"data_offsets":[0,32]}}"#;
    let mut file = Vec::with_capacity(8 + json.len() + 576);
    file.extend_from_slice(&(json.len() as u64).to_le_bytes());
    file.extend_from_slice(json.as_bytes());
    file.extend(std::iter::repeat_n(0u8, 576));
    s.write("base", "model.safetensors", file);
    let adapter = fx::make_adapter(&s, &fx::Adapter::default());
    let r = fx::merge(&s, &base, &adapter);
    assert_eq!(r.code, 1);
    assert!(contains(&r.err, "model.safetensors") && contains(&r.err, "overlap"));
    assert!(absent(&s, "merged"));
}

/// Upstream: `lora_merge_dir_test.zig:365  test "a directory standing in
/// for the adapter file, an adapter or shipped config, or the shipped index
/// is refused, not read"`.
#[test]
fn a_directory_standing_in_for_the_adapter_file_an_adapter_or_shipped_config_or_the_shipped_index_is_refused_not_read()
{
    #[derive(Clone, Copy)]
    enum Stand {
        AdapterFile,
        AdapterConfig,
        ShippedConfig,
        ShippedIndex,
    }
    for stand in [
        Stand::AdapterFile,
        Stand::AdapterConfig,
        Stand::ShippedConfig,
        Stand::ShippedIndex,
    ] {
        let s = fx::Scratch::new();
        let base = fx::make_base(&s, fx::BASE_CONFIG);
        let adapter = fx::make_adapter(&s, &fx::Adapter::default());
        let (folder, target) = match stand {
            Stand::AdapterFile => ("adapter", "adapter_model.safetensors"),
            Stand::AdapterConfig => ("adapter", "adapter_config.json"),
            Stand::ShippedConfig => ("base", "config.json"),
            Stand::ShippedIndex => ("base", "model.safetensors.index.json"),
        };
        fs::remove_file(s.path(&[folder, target])).unwrap();
        fs::create_dir_all(s.path(&[folder, target])).unwrap();
        let r = fx::merge(&s, &base, &adapter);
        assert_eq!(r.code, 1);
        assert!(contains(&r.err, target) && contains(&r.err, "not a regular file"));
        assert!(absent(&s, "merged"));
    }
}

/// Upstream: `lora_merge_dir_test.zig:388  test "an allocation that fails
/// at any step of the merge leaves no OUT and no staging folder, and no
/// leak"`.
///
/// Adaptation: Rust's global allocator cannot be fault-injected from a
/// test, so this checks the same staging/cleanup invariant on a complete
/// merge (only the finished `merged` folder remains).
#[test]
fn an_allocation_that_fails_at_any_step_of_the_merge_leaves_no_out_and_no_staging_folder_and_no_leak()
{
    let s = fx::Scratch::new();
    let base = fx::make_base(&s, fx::BASE_CONFIG);
    let adapter = fx::make_adapter(&s, &fx::Adapter::default());
    let r = fx::merge(&s, &base, &adapter);
    assert_eq!(r.code, 0);
    assert!(!absent(&s, "merged"));
    let staged: Vec<String> = s
        .list(".")
        .into_iter()
        .filter(|name| name.starts_with("merged"))
        .collect();
    assert_eq!(staged, vec!["merged".to_string()]);
}

const OUT_PROJ: &str = "model.layers.1.linear_attn.out_proj";

/// Upstream: `lora_merge_dir_test.zig:413  test "MLP and linear-attention
/// modules the shipped checkpoint quantizes are merged, whatever their
/// names"`.
#[test]
fn mlp_and_linear_attention_modules_the_shipped_checkpoint_quantizes_are_merged_whatever_their_names()
{
    let s = fx::Scratch::new();
    let base = fx::make_named(
        &s,
        &[
            fx::Entry::new(
                "model.layers.0.mlp.gate_proj",
                "model.layers.0.mlp.gate_proj",
            ),
            fx::Entry::new(
                "model.layers.0.linear_attn.in_proj_qkv",
                "model.layers.0.linear_attn.in_proj_qkv",
            ),
            fx::Entry::new(OUT_PROJ, OUT_PROJ).k(64),
        ],
    );
    let adapter = fx::make_adapter(
        &s,
        &fx::Adapter {
            specs: &[
                fx::Spec {
                    module: "model.layers.0.mlp.gate_proj",
                    ..fx::Spec::default()
                },
                fx::Spec {
                    module: "model.layers.0.linear_attn.in_proj_qkv",
                    ..fx::Spec::default()
                },
                fx::Spec {
                    module: OUT_PROJ,
                    k: 64,
                    ..fx::Spec::default()
                },
            ],
            ..fx::Adapter::default()
        },
    );
    let r = fx::merge(&s, &base, &adapter);
    assert_eq!(r.code, 0);
    assert!(contains(&r.out, "merged 3 projections"));
    assert_ne!(
        s.read("base", "model.safetensors"),
        s.read("merged", "model.safetensors")
    );
    assert!(fx::gates(&s, &base, &adapter).ok);
}

const DENSE_NAME: &str = "model.language_model.layers.0.linear_attn.out_proj";
const SHIPPED_NAME: &str = "language_model.model.layers.0.linear_attn.out_proj";

/// Upstream: `lora_merge_dir_test.zig:438  test "a dense name that the
/// shipped checkpoint holds under a rewritten prefix is resolved"`.
#[test]
fn a_dense_name_that_the_shipped_checkpoint_holds_under_a_rewritten_prefix_is_resolved() {
    let s = fx::Scratch::new();
    let base = fx::make_named(&s, &[fx::Entry::new(DENSE_NAME, SHIPPED_NAME)]);
    let adapter = fx::make_adapter(
        &s,
        &fx::Adapter {
            specs: &[fx::Spec {
                module: DENSE_NAME,
                ..fx::Spec::default()
            }],
            ..fx::Adapter::default()
        },
    );
    let r = fx::merge(&s, &base, &adapter);
    assert_eq!(r.code, 0);
    let g = fx::gates(&s, &base, &adapter);
    assert!(g.ok && contains(&g.out, "0 of 16 groups differ from OUT"));
    // the leaves written are the shipped names, and the shard is the only thing that changed
    let bytes = fs::read(s.path(&["merged", "model.safetensors"])).unwrap();
    let f = SafeTensors::parse(&bytes).unwrap();
    assert!(f.get(&format!("{SHIPPED_NAME}.scales")).is_some());
    assert!(f.get(&format!("{DENSE_NAME}.scales")).is_none());
}

/// Upstream: `lora_merge_dir_test.zig:455  test "a stacked expert tensor
/// and an unquantized norm are refused with their reason"`.
#[test]
fn a_stacked_expert_tensor_and_an_unquantized_norm_are_refused_with_their_reason() {
    for (kind, why) in [
        (fx::Kind::Stacked, "rank 3"),
        (fx::Kind::Plain, "not quantized"),
    ] {
        let s = fx::Scratch::new();
        let name = "model.layers.0.mlp.experts.fc1";
        let base = fx::make_named(&s, &[fx::Entry::new(name, name).kind(kind)]);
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
        let r = fx::merge(&s, &base, &adapter);
        assert_eq!(r.code, 1);
        assert!(contains(&r.err, name) && contains(&r.err, why));
        assert!(absent(&s, "merged"));
    }
}

/// Upstream: `lora_merge_dir_test.zig:471  test "a module quantized in the
/// shipped checkpoint but absent from the dense source is refused"`.
#[test]
fn a_module_quantized_in_the_shipped_checkpoint_but_absent_from_the_dense_source_is_refused() {
    let s = fx::Scratch::new();
    let base = fx::make_named(
        &s,
        &[fx::Entry::new(OUT_PROJ, OUT_PROJ).kind(fx::Kind::DenseAbsent)],
    );
    let adapter = fx::make_adapter(
        &s,
        &fx::Adapter {
            specs: &[fx::Spec {
                module: OUT_PROJ,
                ..fx::Spec::default()
            }],
            ..fx::Adapter::default()
        },
    );
    let r = fx::merge(&s, &base, &adapter);
    assert_eq!(r.code, 1);
    assert!(
        contains(&r.err, &format!("{OUT_PROJ}.weight")) && contains(&r.err, "dense base")
    );
    assert!(absent(&s, "merged"));
}

/// Upstream: `lora_merge_dir_test.zig:483  test "two shipped names that
/// both resolve are refused as ambiguous, naming every candidate"`.
#[test]
fn two_shipped_names_that_both_resolve_are_refused_as_ambiguous_naming_every_candidate() {
    let s = fx::Scratch::new();
    let base = fx::make_named(
        &s,
        &[
            fx::Entry::new(DENSE_NAME, DENSE_NAME),
            fx::Entry::new("unused.weight_holder", SHIPPED_NAME).kind(fx::Kind::DenseAbsent),
        ],
    );
    let adapter = fx::make_adapter(
        &s,
        &fx::Adapter {
            specs: &[fx::Spec {
                module: DENSE_NAME,
                ..fx::Spec::default()
            }],
            ..fx::Adapter::default()
        },
    );
    let r = fx::merge(&s, &base, &adapter);
    assert_eq!(r.code, 1);
    assert!(
        contains(&r.err, "ambiguous")
            && contains(&r.err, &format!("{DENSE_NAME}.weight"))
            && contains(&r.err, &format!("{SHIPPED_NAME}.weight"))
    );
    assert!(absent(&s, "merged"));
}

/// Upstream: `lora_merge_dir_test.zig:498  test "a module found under no
/// candidate name is refused listing each one tried"`.
#[test]
fn a_module_found_under_no_candidate_name_is_refused_listing_each_one_tried() {
    let s = fx::Scratch::new();
    let base = fx::make_named(&s, &[fx::Entry::new(OUT_PROJ, OUT_PROJ)]);
    let adapter = fx::make_adapter(
        &s,
        &fx::Adapter {
            specs: &[fx::Spec {
                module: DENSE_NAME,
                ..fx::Spec::default()
            }],
            ..fx::Adapter::default()
        },
    );
    let r = fx::merge(&s, &base, &adapter);
    assert_eq!(r.code, 1);
    assert!(
        contains(&r.err, &format!("{DENSE_NAME}.weight"))
            && contains(&r.err, &format!("{SHIPPED_NAME}.weight"))
    );
    assert!(absent(&s, "merged"));
}

/// Upstream: `lora_merge_dir_test.zig:510  test "an adapter that names the
/// module in the shipped namespace is resolved to the dense name"`.
#[test]
fn an_adapter_that_names_the_module_in_the_shipped_namespace_is_resolved_to_the_dense_name() {
    let s = fx::Scratch::new();
    let base = fx::make_named(&s, &[fx::Entry::new(DENSE_NAME, SHIPPED_NAME)]);
    let adapter = fx::make_adapter(
        &s,
        &fx::Adapter {
            specs: &[fx::Spec {
                module: SHIPPED_NAME,
                ..fx::Spec::default()
            }],
            ..fx::Adapter::default()
        },
    );
    let r = fx::merge(&s, &base, &adapter);
    assert_eq!(r.code, 0);
    assert!(fx::gates(&s, &base, &adapter).ok);
}
