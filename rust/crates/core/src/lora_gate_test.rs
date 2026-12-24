//! The gates of `merge --quantize` end to end on synthetic folders:
//! identity, zero effect, ratios and the point bound.
//!
//! Port of `zig/src/core/lora_gate_test.zig` (209 lines, 7 walks).

use crate::lora_fixture as fx;
use crate::lora_fixture::{contains, MODULE as module};
use crate::lora_plan as lp;
use crate::lora_shards as sh;
use std::fs;
use tensorfold_safetensors::{DType, SafeTensors};

/// Merges `vals` (n x k) with a zero adapter of `alpha`, then runs the
/// gates: true when they all pass.
///
/// Upstream: `lora_gate_test.zig:19  fn zeroCase`.
fn zero_case(vals: &[f32], n: usize, k: usize, alpha: &str, neg: bool) -> bool {
    let s = fx::Scratch::new();
    let base = fx::make_single(&s, n, k, vals);
    let adapter = fx::make_adapter(
        &s,
        &fx::Adapter {
            specs: &[fx::Spec {
                n,
                k,
                r: 1,
                zero: !neg,
                neg_zero: neg,
                ..fx::Spec::default()
            }],
            alpha,
            rank: "1",
            ..fx::Adapter::default()
        },
    );
    assert_eq!(fx::merge(&s, &base, &adapter).code, 0);
    let g = fx::gates(&s, &base, &adapter);
    assert!(contains(&g.out, "zero effect: true"));
    g.ok
}

/// The reviewer's group [0, 15, 2.5, 0, ...]: shipped scale -1, bias 15,
/// 2.5 coded 13 (value 2).
///
/// Upstream: `lora_gate_test.zig:45  fn tiedGroup`.
fn tied_group() -> [f32; 64] {
    let mut v = [0.0f32; 64];
    v[1] = 15.0;
    v[2] = 2.5;
    v
}

/// OUT's words with code `at` of the single row replaced by `code`,
/// written over the merged shard.
///
/// Upstream: `lora_gate_test.zig:53  fn tamperCode`.
fn tamper_code(s: &fx::Scratch, at: usize, code: u32) {
    let (mut shards, mut err_buf) = fx::shards_at(&s.path(&["merged"]));
    let t = shards
        .get(&mut err_buf, &format!("{module}.weight"))
        .unwrap()
        .unwrap();
    let mut words = [0u32; 8];
    for (i, w) in words.iter_mut().enumerate() {
        *w = u32::from_le_bytes(t.bytes[4 * i..4 * i + 4].try_into().unwrap());
    }
    let shift = 4 * (at % 8);
    words[at / 8] = (words[at / 8] & !(0xfu32 << shift)) | (code << shift);
    let edit = fx::Tensor {
        name: format!("{module}.weight"),
        dtype: DType::U32,
        shape: vec![1, 8],
        bytes: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    fx::overwrite(s, "merged", &[edit]).unwrap();
}

/// Upstream: `lora_gate_test.zig:32  test "a zero adapter on exactly
/// representable tensors passes: zeros, halves and an integer grid"`.
#[test]
fn a_zero_adapter_on_exactly_representable_tensors_passes_zeros_halves_and_an_integer_grid() {
    let zeros = vec![0.0f32; 2 * 64];
    assert!(zero_case(&zeros, 2, 64, "2", false));
    let halves = vec![0.5f32; 2 * 64];
    assert!(zero_case(&halves, 2, 64, "2", false));
    let grid: Vec<f32> = (0..2 * 64).map(|i| (i % 16) as f32).collect();
    assert!(zero_case(&grid, 2, 64, "2", false));
}

/// Upstream: `lora_gate_test.zig:67  test "a zero-effect adapter (alpha 0,
/// or negative-zero factors) must leave every byte: a changed code fails"`.
#[test]
fn a_zero_effect_adapter_alpha_0_or_negative_zero_factors_must_leave_every_byte_a_changed_code_fails()
{
    let v = tied_group();
    for (alpha, neg) in [("0", false), ("2", true)] {
        let s = fx::Scratch::new();
        let base = fx::make_single(&s, 1, 64, &v);
        let adapter = fx::make_adapter(
            &s,
            &fx::Adapter {
                specs: &[fx::Spec {
                    n: 1,
                    k: 64,
                    r: 1,
                    value: if neg { None } else { Some(1.0) },
                    neg_zero: neg,
                    ..fx::Spec::default()
                }],
                alpha,
                rank: "1",
                ..fx::Adapter::default()
            },
        );
        assert_eq!(fx::merge(&s, &base, &adapter).code, 0);
        assert!(fx::gates(&s, &base, &adapter).ok); // untouched: passes
        tamper_code(&s, 2, 12); // 2.5 decodes as 3 instead of 2: the same error as before, a different byte
        let g = fx::gates(&s, &base, &adapter);
        assert!(!g.ok);
        assert!(contains(&g.out, "zero effect but the shard differs"));
    }
}

/// Upstream: `lora_gate_test.zig:85  test "a collapsed grid in one group
/// fails the recomputation although the global ratios pass"`.
#[test]
fn a_collapsed_grid_in_one_group_fails_the_recomputation_although_the_global_ratios_pass() {
    let mut vals = vec![0.0f32; 2048];
    vals[0..64].fill(1.0);
    for g in 1..32 {
        vals[g * 64..g * 64 + 64].fill(0.0);
        vals[g * 64 + 1] = 150.0;
        vals[g * 64 + 2] = 25.0;
    }
    let s = fx::Scratch::new();
    let base = fx::make_single(&s, 1, 2048, &vals);
    let adapter = fx::make_adapter(
        &s,
        &fx::Adapter {
            specs: &[fx::Spec {
                n: 1,
                k: 2048,
                r: 1,
                value: Some(1.0),
                ..fx::Spec::default()
            }],
            alpha: "0.000001",
            rank: "1",
            ..fx::Adapter::default()
        },
    );
    assert_eq!(fx::merge(&s, &base, &adapter).code, 0);
    assert!(fx::gates(&s, &base, &adapter).ok);
    // group 0 of OUT: scale = bias = 0 and every code zero
    let (mut shards, mut err_buf) = fx::shards_at(&s.path(&["merged"]));
    let j = lp::Job {
        module: module.to_string(),
        shipped: None,
        a: String::new(),
        b: String::new(),
        n: 1,
        k: 2048,
        group: 64,
        dtype: DType::U32,
    };
    let mut q = sh::quant_of(&mut err_buf, &mut shards, &j).unwrap();
    q.scales[0] = 0;
    q.biases[0] = 0;
    q.words[0..8].fill(0);
    let edits = [
        fx::Tensor {
            name: format!("{module}.weight"),
            dtype: DType::U32,
            shape: vec![1, 256],
            bytes: q.words.iter().flat_map(|w| w.to_le_bytes()).collect(),
        },
        fx::Tensor {
            name: format!("{module}.scales"),
            dtype: DType::BF16,
            shape: vec![1, 32],
            bytes: q.scales.iter().flat_map(|x| x.to_le_bytes()).collect(),
        },
        fx::Tensor {
            name: format!("{module}.biases"),
            dtype: DType::BF16,
            shape: vec![1, 32],
            bytes: q.biases.iter().flat_map(|x| x.to_le_bytes()).collect(),
        },
    ];
    fx::overwrite(&s, "merged", &edits).unwrap();
    let g = fx::gates(&s, &base, &adapter);
    assert!(!g.ok);
    // the global ratios are fine; the group is not
    assert!(contains(&g.out, "within sanity bound: yes"));
    assert!(contains(&g.out, "1 of 32 groups differ from OUT"));
}

/// Upstream: `lora_gate_test.zig:128  test "identity: appended bytes, a
/// changed byte outside the payload, extra files and a differing file all
/// fail"`.
#[test]
fn identity_appended_bytes_a_changed_byte_outside_the_payload_extra_files_and_a_differing_file_all_fail()
{
    #[derive(Clone, Copy)]
    enum Tamper {
        Append,
        OtherTensor,
        ExtraFile,
        Config,
    }
    for t in [
        Tamper::Append,
        Tamper::OtherTensor,
        Tamper::ExtraFile,
        Tamper::Config,
    ] {
        let s = fx::Scratch::new();
        let base = fx::make_base(&s, fx::BASE_CONFIG);
        let adapter = fx::make_adapter(&s, &fx::Adapter::default());
        assert_eq!(fx::merge(&s, &base, &adapter).code, 0);
        assert!(fx::gates(&s, &base, &adapter).ok);
        let shard = s.read("merged", fx::FILES[2]);
        match t {
            Tamper::Append => {
                let mut appended = shard.clone();
                appended.extend_from_slice(b"extra");
                s.write("merged", fx::FILES[2], appended);
            }
            Tamper::OtherTensor => {
                let at = {
                    let f = SafeTensors::parse(&shard).unwrap();
                    let (_, e) = f
                        .entries()
                        .iter()
                        .find(|(n, _)| n == "backbone.embeddings.weight")
                        .unwrap();
                    f.data_start() + e.start
                };
                let mut copy = shard.clone();
                copy[at] ^= 1;
                s.write("merged", fx::FILES[2], copy);
            }
            Tamper::ExtraFile => s.write("merged", "extra.txt", "x"),
            Tamper::Config => s.write("merged", "config.json", "{}"),
        }
        let g = fx::gates(&s, &base, &adapter);
        assert!(!g.ok);
        assert!(contains(&g.out, "identity: ") && contains(&g.out, "FAIL"));
    }
}

/// Upstream: `lora_gate_test.zig:159  test "a zero adapter whose shard
/// differs fails the identity gate"`.
#[test]
fn a_zero_adapter_whose_shard_differs_fails_the_identity_gate() {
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
    assert_eq!(fx::merge(&s, &base, &adapter).code, 0);
    let shard = s.read("merged", fx::FILES[2]);
    let at = {
        let f = SafeTensors::parse(&shard).unwrap();
        let (_, e) = f
            .entries()
            .iter()
            .find(|(n, _)| n == &format!("{module}.weight"))
            .unwrap();
        f.data_start() + e.start
    };
    let mut copy = shard.clone();
    copy[at] ^= 1;
    s.write("merged", fx::FILES[2], copy);
    let g = fx::gates(&s, &base, &adapter);
    assert!(!g.ok && contains(&g.out, "zero effect but the shard differs"));
}

/// Upstream: `lora_gate_test.zig:176  test "a wrong group in OUT fails the
/// recompute gate even where the precision gates would pass"`.
#[test]
fn a_wrong_group_in_out_fails_the_recompute_gate_even_where_the_precision_gates_would_pass() {
    let v = tied_group();
    let s = fx::Scratch::new();
    let base = fx::make_single(&s, 1, 64, &v);
    let adapter = fx::make_adapter(
        &s,
        &fx::Adapter {
            specs: &[fx::Spec {
                n: 1,
                k: 64,
                r: 1,
                value: Some(0.1),
                ..fx::Spec::default()
            }],
            alpha: "2",
            rank: "1",
            ..fx::Adapter::default()
        },
    );
    assert_eq!(fx::merge(&s, &base, &adapter).code, 0);
    let good = fx::gates(&s, &base, &adapter);
    assert!(good.ok && contains(&good.out, "0 of 1 groups differ from OUT"));
    tamper_code(&s, 2, 5);
    let g = fx::gates(&s, &base, &adapter);
    assert!(!g.ok);
    assert!(contains(&g.out, "1 of 1 groups differ from OUT"));
}

/// Upstream: `lora_gate_test.zig:193  test "identity: a dangling symlink in
/// OUT, or in SHIPPED, fails the gate"`.
#[cfg(unix)]
#[test]
fn identity_a_dangling_symlink_in_out_or_in_shipped_fails_the_gate() {
    let s = fx::Scratch::new();
    let base = fx::make_base(&s, fx::BASE_CONFIG);
    let adapter = fx::make_adapter(&s, &fx::Adapter::default());
    assert_eq!(fx::merge(&s, &base, &adapter).code, 0);
    assert!(fx::gates(&s, &base, &adapter).ok);
    std::os::unix::fs::symlink("no-such-file", s.path(&["merged", "extra.bin"])).unwrap();
    let g = fx::gates(&s, &base, &adapter);
    assert!(!g.ok && contains(&g.out, "extra.bin"));
    fs::remove_file(s.path(&["merged", "extra.bin"])).unwrap();
    std::os::unix::fs::symlink("no-such-file", s.path(&["base", "extra.bin"])).unwrap();
    let g = fx::gates(&s, &base, &adapter);
    assert!(!g.ok && contains(&g.out, "extra.bin"));
}
