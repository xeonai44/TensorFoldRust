//! The shared contract types.
//!
//! Partial port of `zig/src/core/contract/contract.zig` and its children,
//! as the modules that reference them land.
//!
//! Partial port of `zig/src/core/contract/contract.zig` (its `Accum`), as
//! the modules that reference it land.

pub mod act_situ_records;
pub mod affine;
pub mod affine_gather_records;
pub mod affine_verify_records;
pub mod attention_pv;
pub mod attention_pv_records;
pub mod bolt_records;
pub mod bytehinge_cuda_records;
pub mod core_blocks_records;
pub mod cubin;
pub mod delta_slots_ref;
pub mod dense;
pub mod dense_attention_records;
pub mod dory_cuda_records;
pub mod dots_mocr_cuda_records;
pub mod dsv41_attn_records;
pub mod dsv41_cand_records;
pub mod dsv41_compress_records;
pub mod dsv41_dspark_records;
pub mod dsv41_engram_records;
pub mod dsv41_exl3_records;
pub mod dsv41_exl3_rows_records;
pub mod dsv41_experts_records;
pub mod dsv41_fold_records;
pub mod dsv41_fp8_mma_records;
pub mod dsv41_fp8_records;
pub mod dsv41_fp8_tile_records;
pub mod dsv41_fused_records;
pub mod dsv41_glue_records;
pub mod dsv41_glue_tmp_records;
pub mod dsv41_hc_records;
pub mod dsv41_index_records;
pub mod dsv41_mv_mma_records;
pub mod dsv41_mv_records;
pub mod dsv41_route_records;
pub mod dsv41_topk512_records;
pub mod dsv41_vision_records;
pub mod dsv41_x3_records;
pub mod dsv41_xmma_records;
pub mod ernie5_5_records;
pub mod exl3_dense_records;
pub mod exl3_finish_records;
pub mod experts_bf16_records;
pub mod experts_mxfp4_records;
pub mod fakes;
pub mod fatbin_zstd;
pub mod flashnext_35b_records;
pub mod flashnext_ane_records;
pub mod flashnext_attention_records;
pub mod flashnext_cuda_records;
pub mod flashnext_heads_records;
pub mod flashnext_pages_pending;
pub mod flashnext_pending;
pub mod flashnext_tile_records;
pub mod flint_records;
pub mod fsr_records;
pub mod gates;
pub mod gb10_many_records;
pub mod gemma_attention_records;
pub mod gemma_cuda_records;
pub mod glm_cuda_records;
pub mod glm_decode_records;
pub mod glm_dflash_records;
pub mod glm_kv_pending;
pub mod glm_l2pf_pending;
pub mod glm_launch_records;
pub mod glm_mtp_records;
pub mod glm_rows_records;
pub mod glm_sampling_pending;
pub mod glm_tap_records;
pub mod grouped_records;
pub mod h3_image_records;
pub mod hip_records;
pub mod hip_records_apply_rows;
pub mod hip_records_columns;
pub mod hip_records_dense_text;
pub mod hip_records_draft;
pub mod hip_records_dsv41;
pub mod hip_records_embed;
pub mod hip_records_exl3;
pub mod hip_records_families;
pub mod hip_records_gdn;
pub mod hip_records_glm_ocr;
pub mod hip_records_inkling2;
pub mod hip_records_inkling2_conv;
pub mod hip_records_inkling2_dense;
pub mod hip_records_inkling2_experts;
pub mod hip_records_inkling2_logits;
pub mod hip_records_inkling2_loop;
pub mod hip_records_inkling2_norms;
pub mod hip_records_item;
pub mod hip_records_joint;
pub mod hip_records_lighton_ocr;
pub mod hip_records_nvfp4;
pub mod hip_records_pair;
pub mod hip_records_prompt;
pub mod hip_records_qwen3;
pub mod hip_records_qwen_vision;
pub mod hip_records_relu2_widths;
pub mod hip_records_router;
pub mod hip_records_score;
pub mod hip_records_score_rows;
pub mod hip_records_skew;
pub mod hip_records_sparse;
pub mod hip_records_stream;
pub mod hip_records_stream_plain;
pub mod hip_records_stream_swiglu;
pub mod hip_records_tail;
pub mod hip_records_tap;
pub mod hip_records_tfq6;
pub mod hip_records_vision;
pub mod hc_activation_records;
pub mod hsaco;
pub mod hy4_attend_records;
pub mod hy4_engram_fp8_records;
pub mod hy4_experts_records;
pub mod hy4_ihc_hc_records;
pub mod hy4_ihc_records;
pub mod hy4_index_paged_records;
pub mod hy4_index_records;
pub mod hy4_mla_paged_records;
pub mod hy4_nax_records;
pub mod hy4_project_records;
pub mod hy4_route_records;
pub mod hy4_route_rows_records;
pub mod hy4_rows_records;
pub mod idol_cuda_records;
pub mod idol_decoder_cuda_records;
pub mod idol_dino_records;
pub mod idol_records;
pub mod inc4_pending;
pub mod inkling2_attention_metal_records;
pub mod inkling2_attn_records;
pub mod inkling2_attn_ref;
pub mod inkling2_attn_xpu;
pub mod inkling2_dense_metal_records;
pub mod inkling2_dflash2_metal_records;
pub mod inkling2_dspark_metal_records;
pub mod inkling2_dspark_records;
pub mod inkling2_dspark_units_metal_records;
pub mod inkling2_exl3_draft_metal_records;
pub mod inkling2_exl3_units_metal_records;
pub mod inkling2_exl3_wave_metal_records;
pub mod inkling2_experts_metal_records;
pub mod inkling2_experts_records;
pub mod inkling2_glue_metal_records;
pub mod inkling2_loop_metal_records;
pub mod inkling2_mma_metal_records;
pub mod inkling2_ops_records;
pub mod inkling2_runtime_metal_records;
pub mod inkling2_sample_metal_records;
pub mod inkling2_small_metal_records;
pub mod inkling2_tree_metal_records;
pub mod lane_fused_records;
pub mod lane_half_records;
pub mod lfm2_moe_cuda_records;
pub mod lfm2_records;
pub mod lfm3_cuda_records;
pub mod lfm3_records;
pub mod limits;
pub mod ling_mla_records;
pub mod ling_route_records;
pub mod loop_cuda_records;
pub mod measurements;
pub mod metal_pair_records;
pub mod mhc_cuda_records;
pub mod minimax_cuda_records;
pub mod minimax_draft_records;
pub mod minimax_glue_records;
pub mod minimax_nax_records;
pub mod minimax_records;
pub mod minimax_route_records;
pub mod mla_cuda_records;
pub mod mlp128_records;
pub mod modelopt_lane_records;
pub mod moss_image_cuda_records;
pub mod moss_image_decoder_records;
pub mod moss_image_encoder_records;
pub mod moss_image_records;
pub mod nemo_audio_cuda_records;
pub mod nemotron_attention_records;
pub mod nemotron_draw_records;
pub mod nemotron_experts_records;
pub mod nemotron_pages_records;
pub mod nemotron_prompt_mask_records;
pub mod nemotron_prompt_records;
pub mod nemotron_ssd_records;
pub mod nvcc_133_records;
pub mod nvfp4_experts32_records;
pub mod nvfp4_fact_records;
pub mod nvfp4_tile_pending;
pub mod penalties_records;
pub mod penalty_sampling_records;
pub mod pocket_records;
pub mod prompt_index_records;
pub mod proposal_sampling_pending;
pub mod proposal_sampling_records;
pub mod q27_mixed_records;
pub mod q27_out_sums_records;
pub mod q27_qk_records;
pub mod q27_stack_sums;
pub mod q27_stack_records;
pub mod qmmf_many_records;
pub mod qmmf_prompt_records;
pub mod qwen27_moe_records;
pub mod qwen27_prompt_records;
pub mod qwen3_asr_cuda_records;
pub mod qwen3_asr_xpu_records;
pub mod qwen4_moe_records;
pub mod qwen4_records;
pub mod qwen_bf16_norm_records;
pub mod qwen_decode_pending;
pub mod qwen_decode_w2_records;
pub mod qwen_exlr8_records;
pub mod qwen_int8_tiles_records;
pub mod qwen_merge_wide_records;
pub mod qwen_prompt_coop_records;
pub mod qwen_prompt_stages2_records;
pub mod qwen_served_records;
pub mod qwen_whole_records;
pub mod reference_threads;
pub mod register;
pub mod registry;
pub mod registry_cuda_sets;
pub mod registry_extra;
pub mod registry_family_records;
pub mod registry_glm;
pub mod registry_int4;
pub mod registry_joins;
pub mod registry_learning;
pub mod registry_media;
pub mod registry_metal;
pub mod registry_prompt;
pub mod registry_qwen4;
pub mod registry_shared_attention;
pub mod registry_sparse_index;
pub mod registry_target;
pub mod registry_tfq3;
pub mod registry_union;
pub mod registry_zonos3;
pub mod ricursive_attn_records;
pub mod ricursive_cuda_records;
pub mod ricursive_prep_records;
pub mod ricursive_records;
pub mod ricursive_tp2_draft_records;
pub mod ricursive_tp2_records;
pub mod roce_sum_records;
pub mod row_cuda_records;
pub mod row_wide_records;
pub mod rows;
pub mod scale_index_records;
#[cfg(test)]
pub mod seed_test;
pub mod sensenova_linear_records;
pub mod sensenova_mhc_records;
pub mod simd_half_records;
pub mod simd_pairs_records;
pub mod spark25_records;
pub mod spark_cuda_records;
pub mod sparse_attention_records;
pub mod steer;
pub mod steer_records;
pub mod text_pair;
pub mod tfq3_records;
pub mod tree_round_metal_records;
pub mod uocr_decoder_records;
pub mod uocr_records;
pub mod uocr_vision_attn_records;
pub mod uocr_vision_glue_records;
pub mod uocr_vision_maps_records;
pub mod vit_records;
pub mod vulkan_records;
pub mod weight_only_records;
pub mod window_rows_records;
pub mod xe2_dpas;
pub mod xe2_dpas_cases;
pub mod xpu_attn_ref;
pub mod xpu_limits;
pub mod xpu_merge_ref;
pub mod xpu_pref_ref;
pub mod xpu_records;
pub mod xpu_records_inkling2;
pub mod xpu_ref;
pub mod zebin;
pub mod zeinfo;
pub mod zig_random;
pub mod zonos3_cuda_records;

#[cfg(test)]
mod pending_132_test;
#[cfg(test)]
mod qwen4_cuda_receipts_test;
#[cfg(test)]
mod registry_pending_test;

/// Where an accumulation rounds.
///
/// Upstream: `contract/contract.zig:5  pub const Accum`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Accum {
    F32,
    F16,
    Bf16,
    None,
}

/// A call's size: input rows, outputs a row, and the inputs each output's
/// sums reduce over.
///
/// Upstream: `contract/contract.zig:55  pub const Shape`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Shape {
    pub rows: usize,
    pub n: usize,
    pub k: usize,
}

/// A value's class: the non-finite gate compares classes element by
/// element, tolerance-free.
///
/// Upstream: `contract/contract.zig:46  pub const Class`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Class {
    Finite,
    Nan,
    PosInf,
    NegInf,
}

/// The value's class (upstream `classOf`, contract.zig:48).
pub fn class_of(v: f64) -> Class {
    if v.is_nan() {
        return Class::Nan;
    }
    if v.is_infinite() {
        return if v > 0.0 { Class::PosInf } else { Class::NegInf };
    }
    Class::Finite
}

/// fp32 to bf16 bits, round to nearest even (NaN stays NaN) — upstream's
/// `toBf16` alias of `bf16_round.bits` (contract.zig:41).
pub use crate::bf16_round::bits as to_bf16;

/// bf16 bits to fp32 (upstream `fromBf16`, contract.zig:43).
pub fn from_bf16(h: u16) -> f32 {
    f32::from_bits((h as u32) << 16)
}

/// An accumulator's unit roundoff: half its ulp at 1 (upstream
/// contract.zig:8 unit).
pub fn unit(a: Accum) -> f64 {
    match a {
        Accum::F32 => 2f64.powi(-24),
        Accum::F16 => 2f64.powi(-11),
        Accum::Bf16 => 2f64.powi(-8),
        Accum::None => 0.0,
    }
}

/// An output element as the device writes it; raw outputs are compared by
/// the kernel's own check (upstream contract.zig:18 Elem).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Elem {
    F32,
    Bf16,
    F16,
    Raw,
}

/// The element's stored bytes (upstream contract.zig:20 size).
pub fn size(e: Elem) -> usize {
    match e {
        Elem::F32 => 4,
        Elem::Bf16 | Elem::F16 => 2,
        Elem::Raw => 1,
    }
}

/// Element `i` of `bytes` read as `e` (little-endian, as both backends
/// write) (upstream contract.zig:29 read).
pub fn read(e: Elem, bytes: &[u8], i: usize) -> f64 {
    match e {
        Elem::F32 => f32::from_le_bytes(bytes[4 * i..][..4].try_into().expect("4 bytes")) as f64,
        Elem::Bf16 => from_bf16(u16::from_le_bytes(bytes[2 * i..][..2].try_into().expect("2 bytes"))) as f64,
        Elem::F16 => crate::exl3_format::f64_of_f16_bits(u16::from_le_bytes(
            bytes[2 * i..][..2].try_into().expect("2 bytes"),
        )),
        Elem::Raw => bytes[i] as f64,
    }
}

/// One dimension's edges: its tile, the step a valid size moves by, and
/// the smallest valid size (size 0: no edges) (upstream contract.zig:58
/// Tile).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tile {
    pub size: usize,
    pub step: usize,
    pub min: usize,
}

impl Default for Tile {
    fn default() -> Tile {
        Tile {
            size: 0,
            step: 1,
            min: 1,
        }
    }
}

/// The five gates, in the order a kernel meets them (upstream
/// contract.zig:61 Gate).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Gate {
    Nonfinite,
    Repeat,
    Shapes,
    Sums,
    Limits,
}

/// A shipped kernel's reported failure: that gate must keep failing, and
/// says KNOWN until a fix lands (upstream contract.zig:64 Known).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Known<'a> {
    pub gate: Gate,
    pub finding: &'a str,
}

/// How a kernel treats NaN and infinities: as float64 arithmetic on its
/// formula does, or by a rule it states (upstream contract.zig:67 Nan).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Nan<'a> {
    #[default]
    Propagate,
    Stated(&'a str),
}

/// Gate 4: the least factor by which its inputs must make fp16 and bf16
/// sums miss (0: not provable; `why` says why) (upstream contract.zig:70
/// Sums).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sums<'a> {
    pub f16: f64,
    pub bf16: f64,
    pub why: &'a str,
    pub exact: bool,
}

impl Default for Sums<'_> {
    fn default() -> Sums<'static> {
        Sums {
            f16: 100.0,
            bf16: 100.0,
            why: "",
            exact: true,
        }
    }
}

/// A kernel's registration: what it computes in, what it may touch, where
/// it is served and what it replaces (upstream contract.zig:73 Spec).
pub struct Spec<'a> {
    pub name: String,
    pub accum: Accum,
    /// The longest chain of roundings any output's sums pass through at a
    /// shape.
    pub depth: fn(Shape) -> usize,
    /// fp32 roundings after the sums (scales, rsqrt, exp): each adds
    /// 2^-24 of the value to the bound.
    pub ops: f64,
    /// Roundings to the output's own type before its last one (a bf16
    /// product of bf16 values).
    pub mids: f64,
    pub out: Elem,
    /// The precision a kernel stores at when that is narrower than `out`
    /// (bf16 values in fp32 words); None means `out`.
    pub store: Option<Elem>,
    pub in_place: bool,
    /// A replacement kernel's outputs must equal this kernel's bits on the
    /// same inputs.
    pub replaces: Option<&'a str>,
    pub nan: Nan<'a>,
    /// Edges in rows, outputs a row and the reduction length.
    pub tiles: [Tile; 3],
    /// Shapes the engine calls it at: the shapes gate runs each, and the
    /// largest bounds the edges.
    pub served: &'a [Shape],
    pub sums: Sums<'a>,
    pub known: Option<Known<'a>>,
}

impl<'a> Spec<'a> {
    /// A spec with upstream's defaults (the fields the struct gives).
    pub fn new(name: impl Into<String>, accum: Accum, depth: fn(Shape) -> usize, out: Elem, served: &'a [Shape]) -> Spec<'a> {
        Spec {
            name: name.into(),
            accum,
            depth,
            ops: 0.0,
            mids: 0.0,
            out,
            store: None,
            in_place: false,
            replaces: None,
            nan: Nan::Propagate,
            tiles: [Tile::default(); 3],
            served,
            sums: Sums::default(),
            known: None,
        }
    }
}

/// Half an output ulp relative to the value: the output's own rounding
/// (upstream contract.zig:98 outUnit).
fn out_unit(e: Elem) -> f64 {
    match e {
        Elem::F32 => 2f64.powi(-24),
        Elem::Bf16 => 2f64.powi(-8),
        Elem::F16 => 2f64.powi(-11),
        Elem::Raw => 0.0,
    }
}

/// The smallest step an output can take near zero: a floor no rounding can
/// go under (upstream contract.zig:108 outFloor).
fn out_floor(e: Elem) -> f64 {
    match e {
        Elem::F32 => f64::from_bits(1), // 2^-149
        Elem::Bf16 => 2f64.powi(-133),
        Elem::F16 => 2f64.powi(-24),
        Elem::Raw => 0.0,
    }
}

/// gamma(d) = d u / (1 - d u): the worst relative error of a d-deep chain
/// of roundings at unit roundoff u (upstream contract.zig:118 gamma).
pub fn gamma(d: f64, u: f64) -> f64 {
    if d * u < 0.5 {
        d * u / (1.0 - d * u)
    } else {
        1.0
    }
}

/// The allowed |got - want|: the sums' gamma(depth) of their terms'
/// magnitude, the ops, then the store's rounding (upstream
/// contract.zig:123 bound).
pub fn bound(s: &Spec<'_>, shape: Shape, want: f64, mag: f64) -> f64 {
    let st = s.store.unwrap_or(s.out);
    let work = gamma((s.depth)(shape) as f64, unit(s.accum)) * mag
        + (s.ops * 2f64.powi(-24) + s.mids * out_unit(st)) * want.abs();
    work + out_unit(st) * (want.abs() + work) + out_floor(st)
}

/// The allowed |got - want| when every sum is exact in fp32 in any order
/// (gate 4's inputs): the ops and the rounding (upstream contract.zig:130
/// boundExact).
pub fn bound_exact(s: &Spec<'_>, want: f64) -> f64 {
    let st = s.store.unwrap_or(s.out);
    let work = (s.ops * 2f64.powi(-24) + s.mids * out_unit(st)) * want.abs();
    work + out_unit(st) * (want.abs() + work) + out_floor(st)
}

/// The served shapes, then per tiled dimension of the first: least,
/// tile - step, tile, tile + step, largest served (upstream
/// contract.zig:137 shapes).
pub fn shapes(s: &Spec<'_>) -> Vec<Shape> {
    let mut out: Vec<Shape> = Vec::new();
    for x in s.served {
        add(&mut out, *x);
    }
    let base = s.served[0];
    for (d, t) in s.tiles.iter().enumerate() {
        if t.size == 0 {
            continue;
        }
        let mut top: usize = 0;
        for x in s.served {
            top = top.max(dim(*x, d));
        }
        for v in [t.min, t.size.saturating_sub(t.step), t.size, t.size + t.step, top] {
            if v < t.min || v > top || v % t.step != 0 {
                continue;
            }
            let mut x = base;
            set(&mut x, d, v);
            add(&mut out, x);
        }
    }
    out
}

fn dim(x: Shape, d: usize) -> usize {
    match d {
        0 => x.rows,
        1 => x.n,
        _ => x.k,
    }
}

fn set(x: &mut Shape, d: usize, v: usize) {
    match d {
        0 => x.rows = v,
        1 => x.n = v,
        _ => x.k = v,
    }
}

fn add(out: &mut Vec<Shape>, x: Shape) {
    if !out.contains(&x) {
        out.push(x);
    }
}


#[cfg(test)]
mod tests {
    use super::*;

    fn flat(_: Shape) -> usize {
        1
    }

    #[test]
    fn classes_are_exact_and_the_bound_grows_with_depth_magnitude_and_the_outputs_rounding() {
        // upstream contract.zig:182's test
        assert_eq!(class_of(f64::NAN), Class::Nan);
        assert_eq!(class_of(f64::NEG_INFINITY), Class::NegInf);
        assert_eq!(class_of(-0.0), Class::Finite);
        let mut s = Spec::new(
            "t",
            Accum::F32,
            flat,
            Elem::Bf16,
            &[Shape { rows: 1, n: 1, k: 1 }],
        );
        let b = bound(&s, Shape { rows: 1, n: 1, k: 64 }, 1.0, 1.0);
        assert!(b > 2f64.powi(-8) && b < 2f64.powi(-8) + 2f64.powi(-20), "{b}");
        s.out = Elem::F32;
        assert!(bound(&s, Shape { rows: 1, n: 1, k: 1 }, 1.0, 1.0) < 2f64.powi(-22));
        assert_eq!(bound_exact(&s, 0.0), f64::from_bits(1));
        assert_eq!(to_bf16(1.0), 0x3f80);
        assert_eq!(to_bf16(1.0 + 2f32.powi(-8)), 0x3f80); // halfway rounds to even
        assert!(from_bf16(to_bf16(f32::NAN)).is_nan());
    }

    #[test]
    fn edges_the_tile_less_a_step_the_tile_the_tile_plus_a_step_the_least_and_the_largest_served() {
        // upstream contract.zig:198's test
        let s = Spec {
            name: "t".into(),
            accum: Accum::F32,
            depth: flat,
            out: Elem::F32,
            tiles: [
                Tile { size: 16, ..Tile::default() },
                Tile::default(),
                Tile { size: 64, step: 32, min: 32 },
            ],
            served: &[
                Shape { rows: 4, n: 8, k: 128 },
                Shape { rows: 32, n: 8, k: 256 },
            ],
            ..Spec::new("t", Accum::F32, flat, Elem::F32, &[])
        };
        let got = shapes(&s);
        let rows: Vec<usize> = got[2..].iter().filter(|x| x.k == 128).map(|x| x.rows).collect();
        assert_eq!(rows, [1, 15, 16, 17, 32]);
        let ks: Vec<usize> = got[2..].iter().filter(|x| x.rows == 4).map(|x| x.k).collect();
        // 128 is served already
        assert_eq!(ks, [32, 64, 96, 256]);
    }
}
