//! Host source/layout contract walks from `zig/src/families/qwen4/source_test.zig`.
//!
//! Mirrors 11 of the 14 upstream walks that need only host text and bounds:
//! `:23` GDN geometry/alias refusals, `:47` Metal GDN source, `:60` GDN
//! strided kept frames, `:80` HC source geometry, `:99` HC reservation reuse,
//! `:118` HC conflicting/repeated reservations, `:131` HC layout, `:148` QSA
//! source, `:179` QSA repeated reservations, `:195` QSA conflicting/repeated
//! reservations and `:235` PLE conflicting/repeated reservations.
//!
//! Labelled adaptation: qwen4's existing port maps the QSA `top > 512`
//! refusal to `SourceError::Attention(Qwen4AttentionShape)` instead of
//! upstream's `Qwen4MetalIndexBudget`; the walk pins the refusal without
//! renaming the existing port. The three remaining upstream walks need CUDA
//! kernel texts (`flashnext_gdn.cu`, `qwen4_gdn.cu`, `qwen4_ple.cu` in
//! `src/families/flashnext/hybrid_ple_source.zig` and `kernels/cuda/`) or the
//! full native registry source walk and stay documented gaps.

use tensorfold_core::weight_only::Range;
use tensorfold_flashnext::hybrid_hc_sources::{self, HcSourcesError};
use tensorfold_flashnext::hybrid_sources::{Gdn, HybridSourceError};
use tensorfold_qwen4::cuda_attention::Geometry as AttnGeometry;
use tensorfold_qwen4::cuda_gdn::{self, GdnError, Params};
use tensorfold_qwen4::hc_layout::{self, Call, Geometry as HcGeometry, HcError, Op};
use tensorfold_qwen4::metal_attention_source::{self, SourceError};
use tensorfold_qwen4::metal_hc;
use tensorfold_qwen4::metal_ple::{self, PleError};

const FN_GDN: &str = include_str!("../../../kernels/metal/decode/fn_gdn.metal");
const Q4_GDN: &str =
    include_str!("../../../kernels/metal/flashnext/q4_gdn_step_af87f500308a9afb.metal");
const Q4_HC_NORM: &str =
    include_str!("../../../kernels/metal/flashnext/q4_hc_norm_none_4e0640a899baccfe.metal");
const Q4_PLE_GATE: &str =
    include_str!("../../../kernels/metal/flashnext/q4_ple_gate_6b4b48a5b2338042.metal");
const Q4_PLE_CONV: &str =
    include_str!("../../../kernels/metal/flashnext/q4_ple_conv_f30f7bbf4be76b4e.metal");

fn qsa_files() -> [&'static str; 6] {
    [
        include_str!("../../../kernels/metal/flashnext/q4_attn_prep_63a42a6cd8e0434a.metal"),
        include_str!("../../../kernels/metal/flashnext/q4_idx_pool_6d826f5ebecec197.metal"),
        include_str!("../../../kernels/metal/flashnext/q4_idx_scores_44c714a153f460b5.metal"),
        include_str!("../../../kernels/metal/flashnext/q4_idx_select_4092b8bd389cc7ed.metal"),
        include_str!("../../../kernels/metal/flashnext/q4_attn_parts_f6b4ffe8e2609998.metal"),
        include_str!("../../../kernels/metal/flashnext/q4_attn_merge_gate_7070840cd3c22e98.metal"),
    ]
}

fn qsa_geometry() -> AttnGeometry {
    AttnGeometry {
        heads: 24,
        kv: 4,
        index_heads: 4,
        index_dim: 128,
        rotary: 64,
        ratio: 8,
        top: 128,
    }
}

/// Mirrors `source_test.zig:23  test "Qwen4 GDN: runtime geometry and alias
/// refusals precede any driver call"`.
#[test]
fn gdn_runtime_geometry_and_alias_refusals_precede_any_driver_call() {
    let p = Params {
        rows: 3,
        keys: 1,
        values: 2,
        eps: 1e-6,
        ..Params::default()
    };
    let s = cuda_gdn::sizes(p).expect("shape admitted");
    assert_eq!(s.state, 131072);
    assert_eq!(s.projection, 3 * 772 * 2);
    let needs = [
        s.projection,
        s.conv_state,
        s.conv_weight,
        s.state,
        s.scalar,
        s.scalar,
        s.norm,
        s.output,
        s.sums,
        s.snapshots,
    ];
    let mut ranges: [Range; 10] = std::array::from_fn(|i| Range {
        address: 0x100_0000 * (i + 1),
        len: needs[i],
    });
    cuda_gdn::validate(p, ranges).expect("fresh ranges admitted");
    let fresh = ranges[9];
    ranges[9] = ranges[3];
    assert_eq!(cuda_gdn::validate(p, ranges), Err(GdnError::Qwen4GdnBuffer));
    let mut one = p;
    one.rows = 1;
    cuda_gdn::validate(one, ranges).expect("one-row state reuse admitted");
    ranges[9].address += 4;
    assert_eq!(
        cuda_gdn::validate(one, ranges),
        Err(GdnError::Qwen4GdnAlias)
    );
    ranges[9] = fresh;
    ranges[9].len -= 4;
    assert_eq!(cuda_gdn::validate(p, ranges), Err(GdnError::Qwen4GdnBuffer));
    assert_eq!(
        cuda_gdn::sizes(Params {
            rows: 1,
            keys: 3,
            values: 4,
            eps: 1e-6,
            ..Params::default()
        }),
        Err(GdnError::Qwen4GdnShape)
    );
}

/// Mirrors `source_test.zig:47  test "Qwen4 source: Metal reuses Flash Next's
/// recurrence and exact F32 norm and convolution weights"`.
#[test]
fn source_metal_reuses_flash_next_recurrence_and_exact_f32_norm_and_convolution_weights() {
    let text = Gdn::metal(FN_GDN, Q4_GDN, 1, 2, false).expect("source generated");
    assert!(text.contains("GDN_NK = 1, GDN_NV = 2"));
    assert!(text.contains("const device float* NW"));
    assert!(text.contains("bfloat(y * fsilu(z))"));
    assert_eq!(
        Gdn::metal(FN_GDN, Q4_GDN, 3, 4, false),
        Err(HybridSourceError::HybridGdnShape)
    );
    assert_eq!(
        Gdn::metal("invalid", Q4_GDN, 1, 2, false),
        Err(HybridSourceError::HybridSourceChanged)
    );
}

/// Mirrors `source_test.zig:60  test "Qwen4 GDN: strided kept frames count the
/// final extent and require aligned strides"`.
#[test]
fn gdn_strided_kept_frames_count_the_final_extent_and_require_aligned_strides() {
    let p = Params {
        rows: 4,
        keys: 1,
        values: 2,
        eps: 1e-6,
        row_stride: 262144,
        ..Params::default()
    };
    let s = cuda_gdn::sizes(p).expect("strided shape admitted");
    assert_eq!(s.snapshots, 3 * 262144 + 131072);
    assert_eq!(
        cuda_gdn::extent(p, s.conv_state),
        Ok(3 * 262144 + s.conv_state)
    );
    let mut wrong = p;
    wrong.row_stride = 131073;
    assert_eq!(cuda_gdn::sizes(wrong), Err(GdnError::Qwen4GdnShape));
    wrong = p;
    wrong.row_stride = 65536;
    assert_eq!(cuda_gdn::sizes(wrong), Err(GdnError::Qwen4GdnShape));
    let text = Gdn::metal(FN_GDN, Q4_GDN, 1, 2, false).expect("source generated");
    assert!(text.contains("STATE_STRIDE [[buffer(14)]]"));
    assert!(text.contains("STATE_STRIDE / 16"));
    assert!(text.contains("STATE_STRIDE / 2"));
}

/// Mirrors `source_test.zig:80  test "Qwen4 source: HC geometry uses
/// maintained norm mix and dense activation without expert bodies"`.
#[test]
fn source_hc_geometry_uses_maintained_norm_mix_and_dense_activation_without_expert_bodies() {
    let prompt = metal_hc::PROMPT;
    let text = hybrid_hc_sources::metal(Q4_HC_NORM, prompt, 5120, 4).expect("HC source");
    assert_eq!(
        text.matches("[[max_total_threads_per_threadgroup(256)]]")
            .count(),
        4
    );
    assert!(text.contains("D = 5120"));
    assert!(text.contains("qwen4_hc_normed"));
    assert!(text.contains("qwen4_hc_mix"));
    assert!(text.contains("qwen4_dense_act"));
    assert!(!text.contains("pf_router"));
    assert!(!text.contains("HN[r * W + e] ="));
    assert_eq!(
        hybrid_hc_sources::metal("invalid", prompt, 5120, 4),
        Err(HcSourcesError::HybridHcSourceChanged)
    );
    assert_eq!(
        hybrid_hc_sources::metal(Q4_HC_NORM, "invalid", 5120, 4),
        Err(HcSourcesError::HybridHcSourceChanged)
    );
    assert_eq!(
        hybrid_hc_sources::metal(Q4_HC_NORM, prompt, 5119, 4),
        Err(HcSourcesError::HybridHcGeometry)
    );
}

/// Mirrors `source_test.zig:99  test "Qwen4 HC source keeps one reservation
/// across served geometries and attributed inputs"`.
#[test]
fn hc_source_keeps_one_reservation_across_served_geometries_and_attributed_inputs() {
    let prompt = metal_hc::PROMPT;
    for hidden in [2560usize, 5120] {
        for streams in 2..=8 {
            let text = hybrid_hc_sources::metal(Q4_HC_NORM, prompt, hidden, streams)
                .expect("served geometry");
            assert_eq!(
                text.matches("max_total_threads_per_threadgroup(256)")
                    .count(),
                4
            );
        }
    }
    let attributed_recorded = Q4_HC_NORM.replace(
        "[[kernel]]",
        "[[max_total_threads_per_threadgroup(256)]] [[kernel]]",
    );
    let attributed_prompt = prompt.replace(
        "[[kernel]]",
        "[[max_total_threads_per_threadgroup(256)]] [[kernel]]",
    );
    let text = hybrid_hc_sources::metal(&attributed_recorded, &attributed_prompt, 5120, 4)
        .expect("attributed inputs");
    assert_eq!(
        text.matches("max_total_threads_per_threadgroup(256)")
            .count(),
        4
    );
}

/// Mirrors `source_test.zig:118  test "Qwen4 HC rejects conflicting and
/// repeated preceding-line reservations"`.
#[test]
fn hc_rejects_conflicting_and_repeated_preceding_line_reservations() {
    let prompt = metal_hc::PROMPT;
    let conflict = Q4_HC_NORM.replace(
        "[[kernel]]",
        "[[max_total_threads_per_threadgroup(128)]]\n[[kernel]]",
    );
    assert_eq!(
        hybrid_hc_sources::metal(&conflict, prompt, 5120, 4),
        Err(HcSourcesError::HybridHcSourceChanged)
    );
    let repeat = prompt.replace(
        "[[kernel]]",
        "[[max_total_threads_per_threadgroup(256)]]\n[[max_total_threads_per_threadgroup(256)]]\n[[kernel]]",
    );
    assert_eq!(
        hybrid_hc_sources::metal(Q4_HC_NORM, &repeat, 5120, 4),
        Err(HcSourcesError::HybridHcSourceChanged)
    );
}

/// Mirrors `source_test.zig:131  test "Qwen4 HC layout: served geometry and
/// Metal mix omit unused sum outputs"`.
#[test]
fn hc_layout_served_geometry_and_metal_mix_omit_unused_sum_outputs() {
    let g = HcGeometry {
        hidden: 5120,
        streams: 4,
    };
    let p = Call {
        rows: 16,
        width: 14336,
        ..Call::default()
    };
    let sizes = hc_layout::sizes(g, p, Op::Mix).expect("mix sizes");
    let mut ranges: [Range; 4] = std::array::from_fn(|i| Range {
        address: (i + 1) * 0x100_0000,
        len: sizes[i],
    });
    hc_layout::validate(g, p, Op::Mix, &ranges).expect("host mix validated");
    hc_layout::validate_metal(g, p, Op::Mix, &ranges[..3]).expect("metal mix validated");
    assert_eq!(
        hc_layout::validate(g, p, Op::Mix, &ranges[..3]),
        Err(HcError::Qwen4HcBuffer)
    );
    ranges[2] = ranges[1];
    assert_eq!(
        hc_layout::validate_metal(g, p, Op::Mix, &ranges[..3]),
        Err(HcError::Qwen4HcAlias)
    );
    assert_eq!(
        hc_layout::sizes(
            HcGeometry {
                hidden: 5119,
                streams: 4
            },
            p,
            Op::Mix
        ),
        Err(HcError::Qwen4HcGeometry)
    );
    assert_eq!(
        hc_layout::sizes(
            g,
            Call {
                rows: 128,
                width: 65535 * 256 + 1,
                ..Call::default()
            },
            Op::Act
        ),
        Err(HcError::Qwen4HcShape)
    );
}

/// Mirrors `source_test.zig:148  test "Qwen4 QSA source: checked KV4, causal
/// token-major caches and separate output gate"`.
#[test]
fn qsa_source_checked_kv4_causal_token_major_caches_and_separate_output_gate() {
    let g = qsa_geometry();
    let text = metal_attention_source::source(g).expect("QSA source");
    assert_eq!(
        text.matches("[[max_total_threads_per_threadgroup(").count(),
        6
    );
    assert!(text.contains("constexpr int NKV = 4;"));
    assert!(text.contains("constexpr int PW = 14976;"));
    assert!(text.contains("constexpr int RATIO = 8;"));
    assert!(text.contains("size_t(sparse ? ids[j] : j) * KVH * D"));
    assert!(text.contains("bfloat(acc / total)"));
    assert!(!text.contains("bsig(g)"));
    assert!(matches!(
        metal_attention_source::from(g, &["invalid"; 6]),
        Err(SourceError::Changed)
    ));
    let mut wrong = g;
    wrong.top = 513;
    // Labelled adaptation: existing port names the refusal Qwen4AttentionShape.
    assert!(metal_attention_source::source(wrong).is_err());
}

/// Mirrors `source_test.zig:179  test "Qwen4 QSA source rejects repeated
/// threadgroup reservations"`.
#[test]
fn qsa_source_rejects_repeated_threadgroup_reservations() {
    let files = qsa_files();
    let mut attributed: [&str; 6] = [""; 6];
    let owned: Vec<String> = files
        .iter()
        .enumerate()
        .map(|(i, file)| {
            let threads = if i == 3 {
                1024
            } else if i == 1 {
                128
            } else {
                256
            };
            let attribute = format!("[[max_total_threads_per_threadgroup({threads})]] [[kernel]]");
            file.replace("[[kernel]]", &attribute)
        })
        .collect();
    for (i, text) in owned.iter().enumerate() {
        attributed[i] = text;
    }
    let g = qsa_geometry();
    assert!(matches!(
        metal_attention_source::from(g, &attributed),
        Err(SourceError::Changed)
    ));
}

/// Mirrors `source_test.zig:195  test "Qwen4 QSA rejects conflicting and
/// repeated preceding-line reservations"`.
#[test]
fn qsa_rejects_conflicting_and_repeated_preceding_line_reservations() {
    let g = qsa_geometry();
    let mut texts = qsa_files();
    let select = texts[3];
    let conflict = select.replace(
        "[[max_total_threads_per_threadgroup(1024)]]",
        "[[max_total_threads_per_threadgroup(512)]]",
    );
    let mut with_conflict = texts;
    with_conflict[3] = &conflict;
    assert!(matches!(
        metal_attention_source::from(g, &with_conflict),
        Err(SourceError::Changed)
    ));
    let repeat = select.replace(
        "[[max_total_threads_per_threadgroup(1024)]]",
        "[[max_total_threads_per_threadgroup(1024)]] [[max_total_threads_per_threadgroup(1024)]]",
    );
    texts[3] = &repeat;
    assert!(matches!(
        metal_attention_source::from(g, &texts),
        Err(SourceError::Changed)
    ));
}

/// Mirrors `source_test.zig:235  test "Qwen4 PLE rejects conflicting and
/// repeated preceding-line reservations"`.
#[test]
fn ple_rejects_conflicting_and_repeated_preceding_line_reservations() {
    let mut problem = tensorfold_qwen4::fields::Problem::new();
    let mut c =
        tensorfold_qwen4::config::parse(include_bytes!("fixtures/native-dense.json"), &mut problem)
            .expect("native dense fixture");
    c.hidden = 256;
    let conflict = Q4_PLE_GATE.replace(
        "[[kernel]]",
        "[[max_total_threads_per_threadgroup(128)]]\n[[kernel]]",
    );
    assert_eq!(
        metal_ple::from(&c, &conflict, Q4_PLE_CONV),
        Err(PleError::Changed)
    );
    let repeat = Q4_PLE_CONV.replace(
        "[[kernel]]",
        "[[max_total_threads_per_threadgroup(256)]]\n[[max_total_threads_per_threadgroup(256)]]\n[[kernel]]",
    );
    assert_eq!(
        metal_ple::from(&c, Q4_PLE_GATE, &repeat),
        Err(PleError::Changed)
    );
}
