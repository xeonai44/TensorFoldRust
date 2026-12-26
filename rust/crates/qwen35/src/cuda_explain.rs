//! Qwen CUDA TF_EXPLAIN reports. Callers pass the path selected by the real
//! dispatch branch.
//!
//! Port of `zig/src/families/qwen3_5/cuda_explain.zig` (353 lines), emitting
//! through `tensorfold_core::explain`.

use std::io::Write;

use tensorfold_core::explain::{self, Group, Key, Shape};

use crate::cuda_attention::{AttentionShape, Fns};

/// The stored weight format.
///
/// Upstream: `cuda_explain.zig:6  pub const StoredFormat`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StoredFormat {
    Modelopt,
    Exl3,
    Tfq3,
    Tfq5,
    Bf16,
    Affine4,
    AffineN,
    Exlr8,
}

impl StoredFormat {
    fn value(self) -> u16 {
        match self {
            StoredFormat::Modelopt => 0,
            StoredFormat::Exl3 => 1,
            StoredFormat::Tfq3 => 2,
            StoredFormat::Tfq5 => 3,
            StoredFormat::Bf16 => 4,
            StoredFormat::Affine4 => 5,
            StoredFormat::AffineN => 6,
            StoredFormat::Exlr8 => 7,
        }
    }
}

/// The projection path chosen by the selector.
///
/// Upstream: `cuda_explain.zig:7  pub const Projection`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Projection {
    ModeloptPrompt,
    ModeloptDecode,
    Exl3Prompt,
    Exl3Decode,
    Tfq3Prompt,
    Tfq3Decode,
    Tfq5Dense,
    Bf16Rows,
    Int8Prompt,
    AffinePrompt,
    AffinePromptHalf,
    AffinePromptMany,
    AffinePairPrompt,
    AffineDecode,
    AffineDecodeMany,
    WidePrompt,
    WideDecode,
    Exl3Group,
    GroupedExternal,
    Individual,
    Exlr8Dense,
}

impl Projection {
    fn value(self) -> u32 {
        match self {
            Projection::ModeloptPrompt => 0,
            Projection::ModeloptDecode => 1,
            Projection::Exl3Prompt => 2,
            Projection::Exl3Decode => 3,
            Projection::Tfq3Prompt => 4,
            Projection::Tfq3Decode => 5,
            Projection::Tfq5Dense => 6,
            Projection::Bf16Rows => 7,
            Projection::Int8Prompt => 8,
            Projection::AffinePrompt => 9,
            Projection::AffinePromptHalf => 10,
            Projection::AffinePromptMany => 11,
            Projection::AffinePairPrompt => 12,
            Projection::AffineDecode => 13,
            Projection::AffineDecodeMany => 14,
            Projection::WidePrompt => 15,
            Projection::WideDecode => 16,
            Projection::Exl3Group => 17,
            Projection::GroupedExternal => 18,
            Projection::Individual => 19,
            Projection::Exlr8Dense => 20,
        }
    }
}

fn projection_text(path: Projection) -> (&'static str, &'static str, bool) {
    match path {
        Projection::ModeloptPrompt => (
            "cuda_modelopt.Linear.prompt (NVFP4 prompt GEMM)",
            "lane decode: prompt has more than 16 rows, so the prompt GEMM reduces weight reads",
            false,
        ),
        Projection::ModeloptDecode => (
            "cuda_modelopt.Linear.decode (NVFP4 lane rows)",
            "prompt GEMM: decode or a short prompt is at most 16 rows; lane rows preserve decode arithmetic",
            false,
        ),
        Projection::Exlr8Dense => (
            "EXLR8 FP32 rotation and fused trellis rows",
            "EXLR8 retains the original compressed weights and fixed FP32 chains for every row count",
            false,
        ),
        Projection::Exl3Prompt => (
            "EXL3 dense.prompt",
            "EXL3 dense.decode: prompt has more than 16 rows and takes the prompt matrix path",
            false,
        ),
        Projection::Exl3Decode => (
            "EXL3 dense.decode",
            "EXL3 dense.prompt: decode or a short prompt is at most 16 rows; grouped: separate selector",
            false,
        ),
        Projection::Tfq3Prompt => (
            "TFQ3 densePrompt",
            "TFQ3 dense rows: prompt has more than 16 rows; densePrompt uses the stored TFQ3 prompt kernel",
            false,
        ),
        Projection::Tfq3Decode => (
            "TFQ3 dense rows",
            "TFQ3 densePrompt: decode or a short prompt is at most 16 rows and keeps row arithmetic",
            false,
        ),
        Projection::Tfq5Dense => (
            "TFQ5 dense rows",
            "prompt/decode alternatives: the stored TFQ5 kernel owns both widths with its configured prefill kind",
            false,
        ),
        Projection::Bf16Rows => (
            "BF16 denseRows tiles of at most 128 rows",
            "quantized/grouped kernels: stored weights are BF16; 128-row tiles are the kernel's row limit",
            false,
        ),
        Projection::Int8Prompt => (
            "cuda_prompt_int8.projectRows",
            "BF16 affine prompt/decode: the int8 prompt admitted these rows, so no BF16 fallback was taken",
            false,
        ),
        Projection::AffinePrompt => (
            "Affine4 prompt",
            "promptHalf: its GB10 PDL/model/n/k/rows gate did not pass; verify rows: prompt exceeds 16 rows",
            false,
        ),
        Projection::AffinePromptHalf => (
            "Affine4 promptHalf large GB10 tile",
            "ordinary prompt: the screened GB10 large-tile predicate passed; verify rows: prompt exceeds 16 rows",
            false,
        ),
        Projection::AffinePromptMany => (
            "Affine4 promptMany fused projections",
            "individual/verifyMany: common-k affine prompt shapes passed the fused PDL and distinct-output gates",
            true,
        ),
        Projection::AffinePairPrompt => (
            "Affine4 projections + promptMany a/b pair",
            "four individual prompts: rows >= 2048 and the Delta a/b shapes passed; qkv/z stay separate",
            true,
        ),
        Projection::AffineDecode => (
            "Affine4 verify row tiles",
            "prompt: this is decode or at most 16 prompt rows; verifyMany: single projection has no group",
            false,
        ),
        Projection::AffineDecodeMany => (
            "Affine4 verifyMany segmented row tiles",
            "individual launches: shared input/k/sums and affine formats permit one segmented weight pass",
            true,
        ),
        Projection::WidePrompt => (
            "AffineN prompt",
            "AffineN decode: prompt has more than 16 rows and takes the wide prompt kernel",
            false,
        ),
        Projection::WideDecode => (
            "AffineN decode row tiles",
            "AffineN prompt: decode or a short prompt is at most 16 rows and keeps row arithmetic",
            false,
        ),
        Projection::Exl3Group => (
            "EXL3 dense.decodeGroup",
            "individual EXL3 rows: at least two groupable X3 members share one decode weight pass",
            true,
        ),
        Projection::GroupedExternal => (
            "cuda_group_proj.run grouped projection",
            "individual projections: the registered grouped kernel accepted this stored-format shape",
            true,
        ),
        Projection::Individual => (
            "individual stored-format projections",
            "grouped/fused alternatives: format, group count, shape, PDL, precision or output-alias gates failed",
            true,
        ),
    }
}

/// Report a projection path decision.
///
/// Upstream: `cuda_explain.zig:30  pub fn projection`.
#[allow(clippy::too_many_arguments)]
pub fn projection(
    path: Projection,
    format: StoredFormat,
    rows: usize,
    n: usize,
    k: usize,
    prompt: bool,
    on: bool,
    writer: Option<&mut dyn Write>,
) -> Projection {
    if !on {
        return path;
    }
    let (chosen, alternatives, grouped) = projection_text(path);
    let _ = explain::emit(
        on,
        Key {
            group: Group::QwenCudaProjection,
            shape: Shape {
                rows: rows as u32,
                format: format.value(),
                flags: u32::from(prompt) | (u32::from(grouped) << 1) | (path.value() << 2),
                n: n as u32,
                k: k as u32,
                ..Shape::default()
            },
        },
        chosen,
        alternatives,
        writer,
    );
    path
}

/// Report with the process switch.
///
/// Upstream: `cuda_explain.zig:113  pub fn reportProjection`.
pub fn report_projection(
    path: Projection,
    format: StoredFormat,
    rows: usize,
    n: usize,
    k: usize,
    prompt: bool,
) {
    let _ = projection(path, format, rows, n, k, prompt, explain::enabled(), None);
}

/// The router plan chosen.
///
/// Upstream: `cuda_explain.zig:117  pub const RouterPlan`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RouterPlan {
    Small,
    SmallRows,
    Ranked,
    RankedRows,
}

impl RouterPlan {
    fn value(self) -> u16 {
        match self {
            RouterPlan::Small => 0,
            RouterPlan::SmallRows => 1,
            RouterPlan::Ranked => 2,
            RouterPlan::RankedRows => 3,
        }
    }
}

/// Report a router plan decision.
///
/// Upstream: `cuda_explain.zig:118  pub fn router`.
pub fn router(
    plan: RouterPlan,
    rows: usize,
    pairs: usize,
    slots: usize,
    expert_count: usize,
    on: bool,
    writer: Option<&mut dyn Write>,
) -> RouterPlan {
    if !on {
        return plan;
    }
    let (chosen, alternatives) = match plan {
        RouterPlan::Small => (
            "plan_kernel one-block small plan",
            "ranked plan: pairs <= 1024 fit one block; plan_rows: host row count is authoritative (params=0)",
        ),
        RouterPlan::SmallRows => (
            "plan_rows one-block small plan with device row cap",
            "ranked_rows: pairs <= 1024 fit one block; device row cap selects the *_rows kernel",
        ),
        RouterPlan::Ranked => (
            "plan_rank + plan_offsets + plan_scatter",
            "small plan: pairs > 1024 require ranked blocks; *_rows: host row count is authoritative (params=0)",
        ),
        RouterPlan::RankedRows => (
            "plan_rank_rows + plan_offsets + plan_scatter_rows",
            "small_rows: pairs > 1024 require ranked blocks; device row cap selects ranked/scatter *_rows",
        ),
    };
    let _ = explain::emit(
        on,
        Key {
            group: Group::QwenCudaExperts,
            shape: Shape {
                rows: rows as u32,
                segments: slots as u32,
                format: 16 + plan.value(),
                n: expert_count as u32,
                k: pairs as u32,
                ..Shape::default()
            },
        },
        chosen,
        alternatives,
        writer,
    );
    plan
}

/// Report a router plan with the process switch.
///
/// Upstream: `cuda_explain.zig:150  pub fn reportRouter`.
pub fn report_router(plan: RouterPlan, rows: usize, pairs: usize, slots: usize, expert_count: usize) {
    let _ = router(plan, rows, pairs, slots, expert_count, explain::enabled(), None);
}

/// The experts path selected.
///
/// Upstream: `cuda_explain.zig:154  pub const Experts`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Experts {
    Nvfp4Prompt,
    Nvfp4Decode,
    GroupedPrompt,
    GroupedDecode,
}

/// Report the experts path chosen by the stored format and width.
///
/// Upstream: `cuda_explain.zig:155  pub fn experts`.
#[allow(clippy::too_many_arguments)]
pub fn experts(
    wide: bool,
    nvfp4: bool,
    rows: usize,
    pairs: usize,
    slots: usize,
    count: usize,
    on: bool,
    writer: Option<&mut dyn Write>,
) -> Experts {
    let path = if nvfp4 {
        if wide {
            Experts::Nvfp4Prompt
        } else {
            Experts::Nvfp4Decode
        }
    } else if wide {
        Experts::GroupedPrompt
    } else {
        Experts::GroupedDecode
    };
    if !on {
        return path;
    }
    let (chosen, alternatives) = match path {
        Experts::Nvfp4Prompt => (
            "Nvfp4Experts.runFact up + runFact down_f32 (prompt tile arithmetic)",
            "run decode: wide prompt selects runFact tiles; generic Grouped.prompt: NVFP4 has its own kernels",
        ),
        Experts::Nvfp4Decode => (
            "Nvfp4Experts.run up + run down_f32 (decode arithmetic)",
            "runFact prompt: decode width keeps run arithmetic; generic Grouped.decode: NVFP4 has its own kernels",
        ),
        Experts::GroupedPrompt => (
            "Grouped.prompt up + down_bf16 (wide prompt arithmetic)",
            "Grouped.decode: wide prompt changes tiles and down arithmetic to bf16; NVFP4: stored format differs",
        ),
        Experts::GroupedDecode => (
            "Grouped.decode up + down_f32 (decode arithmetic)",
            "Grouped.prompt: decode width preserves fp32 down sums and row bits; NVFP4: stored format differs",
        ),
    };
    let _ = explain::emit(
        on,
        Key {
            group: Group::QwenCudaExperts,
            shape: Shape {
                rows: rows as u32,
                segments: slots as u32,
                format: u16::from(nvfp4),
                flags: u32::from(wide),
                n: count as u32,
                k: pairs as u32,
                ..Shape::default()
            },
        },
        chosen,
        alternatives,
        writer,
    );
    path
}

/// Report the experts path with the process switch.
///
/// Upstream: `cuda_explain.zig:196  pub fn reportExperts`.
pub fn report_experts(
    wide: bool,
    nvfp4: bool,
    rows: usize,
    pairs: usize,
    slots: usize,
    count: usize,
) -> Experts {
    experts(wide, nvfp4, rows, pairs, slots, count, explain::enabled(), None)
}

/// The recurrence path selected.
///
/// Upstream: `cuda_explain.zig:200  pub const Recurrence`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Recurrence {
    PromptChain,
    DeltaChain,
    Slots1,
    Slots2,
    Slots4,
    Slots8,
    Slots16,
}

impl Recurrence {
    fn value(self) -> u16 {
        match self {
            Recurrence::PromptChain => 0,
            Recurrence::DeltaChain => 1,
            Recurrence::Slots1 => 2,
            Recurrence::Slots2 => 3,
            Recurrence::Slots4 => 4,
            Recurrence::Slots8 => 5,
            Recurrence::Slots16 => 6,
        }
    }
}

/// Report a recurrence path decision.
///
/// Upstream: `cuda_explain.zig:201  pub fn recurrence`.
pub fn recurrence(
    path: Recurrence,
    rows: usize,
    segments: usize,
    slots: u8,
    on: bool,
    writer: Option<&mut dyn Write>,
) -> Recurrence {
    if !on {
        return path;
    }
    let chosen = match path {
        Recurrence::PromptChain => "tf_gdn_prefill.chain_kernel (whole one-segment prompt)",
        Recurrence::DeltaChain => "gdn_chain deltaScan without record slots",
        Recurrence::Slots1 => "gdn_slots_1 deltaScan record variant",
        Recurrence::Slots2 => "gdn_slots_2 deltaScan record variant",
        Recurrence::Slots4 => "gdn_slots_4 deltaScan record variant",
        Recurrence::Slots8 => "gdn_slots_8 deltaScan record variant",
        Recurrence::Slots16 => "gdn_slots_16 deltaScan record variant",
    };
    let alternatives = match path {
        Recurrence::PromptChain => {
            "deltaScan: a one-segment prompt takes the prefill chain; record slots: no draft snapshot schedule"
        }
        Recurrence::DeltaChain => {
            "prompt_chain: this is not a one-segment whole prompt; slots variants: record=false"
        }
        _ => {
            "gdn_chain: record=true requires the scheduled slot kernel; other slot counts: register plan differs"
        }
    };
    let _ = explain::emit(
        on,
        Key {
            group: Group::QwenCudaRecurrence,
            shape: Shape {
                rows: rows as u32,
                segments: segments as u32,
                format: path.value(),
                n: u32::from(slots),
                ..Shape::default()
            },
        },
        chosen,
        alternatives,
        writer,
    );
    path
}

/// Report a recurrence path with the process switch.
///
/// Upstream: `cuda_explain.zig:234  pub fn reportRecurrence`.
pub fn report_recurrence(path: Recurrence, rows: usize, segments: usize, slots: u8) {
    let _ = recurrence(path, rows, segments, slots, explain::enabled(), None);
}

/// The attention path selected.
///
/// Upstream: `cuda_explain.zig:238  pub const Attention`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Attention {
    Prompt,
    Fp8Mt2,
    Fp8Rows,
    Bf16Rows,
    Bf16AllRows,
    Fp8W2,
}

impl Attention {
    fn value(self) -> u16 {
        match self {
            Attention::Prompt => 0,
            Attention::Fp8Mt2 => 1,
            Attention::Fp8Rows => 2,
            Attention::Bf16Rows => 3,
            Attention::Bf16AllRows => 4,
            Attention::Fp8W2 => 5,
        }
    }
}

/// Diagnostic tags go through the same selector as the launched function
/// handles.
///
/// Upstream: `cuda_explain.zig:240  pub const fp8_paths`.
pub const FP8_PATHS: Fns<Attention> = Fns {
    w2whole: Attention::Fp8W2,
    mt2_paged: Attention::Fp8Mt2,
    mt2_whole: Attention::Fp8Mt2,
    join: Attention::Fp8Rows,
    paged: Attention::Fp8Rows,
    whole: Attention::Fp8Rows,
};

/// The rows8 selector over the diagnostic tags (upstream derives `Shape`'s
/// fields as an anonymous struct).
#[must_use]
pub fn fp8_paths(shape: AttentionShape) -> Attention {
    crate::cuda_attention::rows8(shape, FP8_PATHS)
}

/// Report an attention path decision.
///
/// Upstream: `cuda_explain.zig:248  pub fn attention`.
#[allow(clippy::too_many_arguments)]
pub fn attention(
    path: Attention,
    rows: usize,
    segments: usize,
    paged: bool,
    join: bool,
    on: bool,
    writer: Option<&mut dyn Write>,
) -> Attention {
    if !on {
        return path;
    }
    let chosen = match path {
        Attention::Prompt => "cuda_prompt.runFrom whole-prompt tensor-core attention",
        Attention::Fp8W2 => "fp8.attn_partial8_whole + tf_q35_attn_rows8_w2_whole + attn_merge",
        Attention::Fp8Mt2 => {
            if paged {
                "fp8.attn_partial + mt2.paged + attn_merge"
            } else {
                "fp8.attn_partial8_whole + mt2.whole + attn_merge"
            }
        }
        Attention::Fp8Rows => {
            if join {
                if paged {
                    "fp8.attn_partial + attn_rows_join + attn_merge"
                } else {
                    "fp8.attn_partial8_whole + attn_rows_join + attn_merge"
                }
            } else if paged {
                "fp8.attn_partial + attn_rows + attn_merge"
            } else {
                "fp8.attn_partial8_whole + attn_rows8_whole + attn_merge"
            }
        }
        Attention::Bf16Rows => {
            if join {
                if paged {
                    "bf16 attn_partial + attn_rows_join + attn_merge"
                } else {
                    "bf16 attn_partial_whole + attn_rows_join + attn_merge"
                }
            } else if paged {
                "bf16 attn_partial + attn_rows + attn_merge"
            } else {
                "bf16 attn_partial_whole + attn_rows_whole + attn_merge"
            }
        }
        Attention::Bf16AllRows => {
            if join {
                "attn_rows_join (all rows, no partial) + attn_merge"
            } else if paged {
                "attn_rows (all rows, no partial) + attn_merge"
            } else {
                "attn_rows_whole (all rows, no partial) + attn_merge"
            }
        }
    };
    let alternatives = match path {
        Attention::Prompt => {
            "partial/rows: one-segment prompt with even GQA ratio takes whole tensor-core tiles"
        }
        Attention::Fp8W2 => {
            "MT2: outside its envelope; ordinary FP8 rows: TF_QWEN_DECODE_W2 qualified whole-cache single-stream decode"
        }
        Attention::Fp8Mt2 => {
            "W2: only outside MT2; ordinary FP8 rows: MT2 context/row qualification passed; BF16 rows: cache storage is FP8"
        }
        Attention::Fp8Rows => {
            "W2: opt-in, SM, layout, rows or context not qualified; MT2: shape not marked MT2; BF16 rows: FP8 cache; whole prompt: not a qualified one-segment prompt"
        }
        Attention::Bf16Rows => {
            "all-rows: opt-in absent or one-row/prompt; FP8/MT2: BF16 cache; whole prompt: layout/rows did not qualify"
        }
        Attention::Bf16AllRows => {
            "partial+rows: all-rows opt-in skips partial work for multi-row BF16 decode; FP8/MT2: BF16 cache"
        }
    };
    let _ = explain::emit(
        on,
        Key {
            group: Group::QwenCudaAttention,
            shape: Shape {
                rows: rows as u32,
                segments: segments as u32,
                format: path.value(),
                flags: u32::from(paged) | (u32::from(join) << 1),
                ..Shape::default()
            },
        },
        chosen,
        alternatives,
        writer,
    );
    path
}

/// Report an attention path with the process switch.
///
/// Upstream: `cuda_explain.zig:310  pub fn reportAttention`.
pub fn report_attention(path: Attention, rows: usize, segments: usize, paged: bool, join: bool) {
    let _ = attention(path, rows, segments, paged, join, explain::enabled(), None);
}

/// The launch path selected.
///
/// Upstream: `cuda_explain.zig:314  pub const Launch`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Launch {
    DirectPrompt,
    DirectLearning,
    DirectPockets,
    GraphCaptureReplay,
    GraphReplay,
}

impl Launch {
    fn value(self) -> u16 {
        match self {
            Launch::DirectPrompt => 0,
            Launch::DirectLearning => 1,
            Launch::DirectPockets => 2,
            Launch::GraphCaptureReplay => 3,
            Launch::GraphReplay => 4,
        }
    }
}

/// Report a Shape.launch decision.
///
/// Upstream: `cuda_explain.zig:315  pub fn launch`.
pub fn launch(
    path: Launch,
    rows: usize,
    segments: usize,
    slots: u8,
    flags: u32,
    on: bool,
    writer: Option<&mut dyn Write>,
) -> Launch {
    if !on {
        return path;
    }
    let (chosen, alternatives) = match path {
        Launch::DirectPrompt => (
            "Shape.launch direct e.body (prompt, never captured)",
            "graph capture/replay: prompt GEMM work dominates launches and prompt shapes are deliberately uncaptured",
        ),
        Launch::DirectLearning => (
            "Shape.launch direct e.body (learning taps active)",
            "graph capture/replay: learning hooks require the direct forward path",
        ),
        Launch::DirectPockets => (
            "Shape.launch direct e.body (pocket contributions active)",
            "graph capture/replay: pocket contributions require the direct forward path",
        ),
        Launch::GraphCaptureReplay => (
            "Shape.launch graph capture + instantiate + first replay",
            "direct: no prompt/learning/pockets exclusion; graph cache miss requires capture before the first replay",
        ),
        Launch::GraphReplay => (
            "Shape.launch cached graph replay",
            "direct: no prompt/learning/pockets exclusion; capture: existing Shape.key graph is reusable",
        ),
    };
    let _ = explain::emit(
        on,
        Key {
            group: Group::QwenCudaLaunch,
            shape: Shape {
                format: path.value(),
                rows: rows as u32,
                segments: segments as u32,
                flags,
                n: u32::from(slots),
                ..Shape::default()
            },
        },
        chosen,
        alternatives,
        writer,
    );
    path
}

/// Report a Shape.launch decision with the process switch.
///
/// Upstream: `cuda_explain.zig:351  pub fn reportLaunch`.
pub fn report_launch(path: Launch, rows: usize, segments: usize, slots: u8, flags: u32) {
    let _ = launch(path, rows, segments, slots, flags, explain::enabled(), None);
}

#[cfg(test)]
mod tests {
    use super::*;

    // Port note: `tensorfold_core::explain::reset_for_test` is compiled only
    // inside core's own test build, so these tests use unique shape keys per
    // group instead of resetting the process-wide seen set. The assertions are
    // otherwise the upstream walk's.

    fn count(haystack: &str, needle: &str) -> usize {
        haystack.matches(needle).count()
    }

    /// Mirrors `cuda_explain_test.zig:10  test "TF_EXPLAIN CUDA projection paths retain decisions, alternatives and exact n/k/rows"`.
    #[test]
    fn projection_paths_retain_decisions_alternatives_and_exact_n_k_rows() {
        use Projection as P;
        use StoredFormat as F;
        let cases = [
            (P::ModeloptDecode, F::Modelopt, 4, 4096, false),
            (P::Exl3Prompt, F::Exl3, 32, 2048, true),
            (P::Tfq3Decode, F::Tfq3, 8, 6144, false),
            (P::Tfq5Dense, F::Tfq5, 17, 4096, true),
            (P::Bf16Rows, F::Bf16, 129, 1024, true),
            (P::Int8Prompt, F::Affine4, 37, 4096, true),
            (P::AffinePromptHalf, F::Affine4, 2048, 48, true),
            (P::AffinePromptMany, F::Affine4, 128, 12288, true),
            (P::AffinePairPrompt, F::Affine4, 4096, 10240, true),
            (P::AffineDecodeMany, F::Affine4, 16, 1024, false),
            (P::WideDecode, F::AffineN, 3, 2048, false),
            (P::Exl3Group, F::Exl3, 2, 4096, false),
            (P::GroupedExternal, F::Modelopt, 12, 4096, false),
            (P::Individual, F::Affine4, 7, 4096, false),
        ];
        let mut buf: Vec<u8> = Vec::new();
        for &(path, format, rows, n, prompt) in &cases {
            let mut off = Vec::new();
            let without = projection(path, format, rows, n, 8192, prompt, false, Some(&mut off));
            let with = projection(path, format, rows, n, 8192, prompt, true, Some(&mut buf));
            assert_eq!(without, with);
            assert_eq!(path, with);
            assert!(off.is_empty());
        }
        let text = std::str::from_utf8(&buf).expect("utf8");
        assert_eq!(cases.len(), count(text, "TF_EXPLAIN qwen_cuda_projection"));
        assert!(text.contains("shape rows=37 context=0 segments=0 format=5"));
        assert!(text.contains("n=4096 k=8192; chosen=cuda_prompt_int8.projectRows"));
        assert!(text.contains("BF16 affine prompt/decode: the int8 prompt admitted these rows"));
        assert!(text.contains("chosen=EXL3 dense.decodeGroup"));
        assert!(text.contains("shared input/k/sums and affine formats"));
        assert!(text.contains("rows >= 2048 and the Delta a/b shapes passed"));
    }

    /// Mirrors `cuda_explain_test.zig:53  test "TF_EXPLAIN CUDA experts preserve wide/decode arithmetic and small/ranked router plans"`.
    #[test]
    fn experts_preserve_wide_decode_arithmetic_and_small_ranked_router_plans() {
        let mut buf: Vec<u8> = Vec::new();
        let mut off = Vec::new();
        for wide in [false, true] {
            for nvfp4 in [false, true] {
                let without = experts(wide, nvfp4, 17, 136, 8, 256, false, Some(&mut off));
                let with = experts(wide, nvfp4, 17, 136, 8, 256, true, Some(&mut buf));
                assert_eq!(without, with);
                let want = if nvfp4 {
                    if wide {
                        Experts::Nvfp4Prompt
                    } else {
                        Experts::Nvfp4Decode
                    }
                } else if wide {
                    Experts::GroupedPrompt
                } else {
                    Experts::GroupedDecode
                };
                assert_eq!(want, with);
            }
        }
        let plans = [
            RouterPlan::Small,
            RouterPlan::SmallRows,
            RouterPlan::Ranked,
            RouterPlan::RankedRows,
        ];
        for (i, plan) in plans.into_iter().enumerate() {
            let without = router(plan, 17, 136 + i * 1024, 8, 256, false, Some(&mut off));
            let with = router(plan, 17, 136 + i * 1024, 8, 256, true, Some(&mut buf));
            assert_eq!(without, with);
        }
        assert!(off.is_empty());
        let text = std::str::from_utf8(&buf).expect("utf8");
        assert!(text.contains("chosen=Nvfp4Experts.runFact up + runFact down_f32"));
        assert!(text.contains("chosen=Grouped.decode up + down_f32"));
        assert!(text.contains("wide prompt changes tiles and down arithmetic to bf16"));
        assert!(text.contains("chosen=plan_rows one-block small plan"));
        assert!(text.contains("chosen=plan_rank_rows + plan_offsets + plan_scatter_rows"));
        assert!(text.contains("pairs > 1024 require ranked blocks"));
    }

    /// Mirrors `cuda_explain_test.zig:83  test "TF_EXPLAIN CUDA recurrence names prompt chain, deltaScan and every record slot variant"`.
    #[test]
    fn recurrence_names_prompt_chain_deltascan_and_every_record_slot_variant() {
        let paths = [
            Recurrence::PromptChain,
            Recurrence::DeltaChain,
            Recurrence::Slots1,
            Recurrence::Slots2,
            Recurrence::Slots4,
            Recurrence::Slots8,
            Recurrence::Slots16,
        ];
        let mut buf: Vec<u8> = Vec::new();
        let mut off = Vec::new();
        for path in paths {
            let without = recurrence(path, 32, 1, 16, false, Some(&mut off));
            let with = recurrence(path, 32, 1, 16, true, Some(&mut buf));
            assert_eq!(without, with);
            assert_eq!(path, with);
        }
        assert!(off.is_empty());
        let text = std::str::from_utf8(&buf).expect("utf8");
        assert_eq!(paths.len(), count(text, "TF_EXPLAIN qwen_cuda_recurrence"));
        assert!(text.contains("chosen=tf_gdn_prefill.chain_kernel"));
        assert!(text.contains("chosen=gdn_slots_16 deltaScan record variant"));
        assert!(text.contains("record=true requires the scheduled slot kernel"));
        assert!(text.contains("deltaScan: a one-segment prompt takes the prefill chain"));
    }

    /// Mirrors `cuda_explain_test.zig:105  test "TF_EXPLAIN CUDA attention names actual whole, MT2, paged, join and all-rows launches"`.
    #[test]
    fn attention_names_actual_whole_mt2_paged_join_and_all_rows_launches() {
        use Attention as A;
        let cases = [
            (A::Prompt, 128, false, false),
            (A::Fp8Mt2, 16, true, false),
            (A::Fp8Mt2, 1, false, false),
            (A::Fp8Rows, 8, false, false),
            (A::Fp8Rows, 8, true, true),
            (A::Bf16Rows, 4, true, false),
            (A::Bf16AllRows, 32, false, false),
            (A::Bf16AllRows, 32, true, true),
        ];
        let mut buf: Vec<u8> = Vec::new();
        let mut off = Vec::new();
        for &(path, rows, paged, join) in &cases {
            let without = attention(path, rows, 1, paged, join, false, Some(&mut off));
            let with = attention(path, rows, 1, paged, join, true, Some(&mut buf));
            assert_eq!(without, with);
        }
        assert!(off.is_empty());
        let text = std::str::from_utf8(&buf).expect("utf8");
        assert!(text.contains("chosen=cuda_prompt.runFrom whole-prompt tensor-core attention"));
        assert!(text.contains("chosen=fp8.attn_partial + mt2.paged + attn_merge"));
        assert!(text.contains("chosen=fp8.attn_partial8_whole + mt2.whole + attn_merge"));
        assert!(text.contains("chosen=bf16 attn_partial + attn_rows + attn_merge"));
        assert!(text.contains("fp8.attn_partial + attn_rows_join + attn_merge"));
        assert!(text.contains("all-rows opt-in skips partial work"));
        assert!(text.contains("MT2 context/row qualification passed"));
    }

    /// Mirrors `cuda_explain_test.zig:136  test "TF_EXPLAIN CUDA Shape.launch preserves direct, capture and replay choices"`.
    #[test]
    fn shape_launch_preserves_direct_capture_and_replay_choices() {
        let paths = [
            Launch::DirectPrompt,
            Launch::DirectLearning,
            Launch::DirectPockets,
            Launch::GraphCaptureReplay,
            Launch::GraphReplay,
        ];
        let mut buf: Vec<u8> = Vec::new();
        let mut off = Vec::new();
        for path in paths {
            let without = launch(path, 8, 1, 4, 1, false, Some(&mut off));
            let with = launch(path, 8, 1, 4, 1, true, Some(&mut buf));
            assert_eq!(without, with);
        }
        assert!(off.is_empty());
        let text = std::str::from_utf8(&buf).expect("utf8");
        assert_eq!(paths.len(), count(text, "TF_EXPLAIN qwen_cuda_launch"));
        assert!(text.contains("chosen=Shape.launch direct e.body (prompt, never captured)"));
        assert!(text.contains("chosen=Shape.launch graph capture + instantiate + first replay"));
        assert!(text.contains("chosen=Shape.launch cached graph replay"));
        assert!(text.contains("existing Shape.key graph is reusable"));
    }

    /// Mirrors `cuda_explain_test.zig:159  test "Qwen attention path: explain follows W2, MT2, paged and joined function selectors"`.
    /// Adaptation: the rows are 7 instead of 8 so this walk's keys do not
    /// collide with the attention test above in the shared seen set, and the
    /// anonymous selector structs are [`AttentionShape`] and
    /// [`Fns<Attention>`] through [`FP8_PATHS`].
    #[test]
    fn attention_path_explain_follows_w2_mt2_paged_and_joined_function_selectors() {
        use crate::cuda_attention::{partial8, rows8, rows8_threads};
        use Attention as A;
        let cases = [
            (AttentionShape::default(), 6u8, A::Fp8Rows),
            (
                AttentionShape {
                    paged: true,
                    ..AttentionShape::default()
                },
                5,
                A::Fp8Rows,
            ),
            (
                AttentionShape {
                    paged: true,
                    join: true,
                    ..AttentionShape::default()
                },
                4,
                A::Fp8Rows,
            ),
            (
                AttentionShape {
                    join: true,
                    ..AttentionShape::default()
                },
                4,
                A::Fp8Rows,
            ),
            (
                AttentionShape {
                    mt2: true,
                    paged: true,
                    ..AttentionShape::default()
                },
                2,
                A::Fp8Mt2,
            ),
            (
                AttentionShape {
                    mt2: true,
                    ..AttentionShape::default()
                },
                3,
                A::Fp8Mt2,
            ),
            (
                AttentionShape {
                    w2: true,
                    ..AttentionShape::default()
                },
                1,
                A::Fp8W2,
            ),
        ];
        let handles = Fns {
            w2whole: 1u8,
            mt2_paged: 2,
            mt2_whole: 3,
            join: 4,
            paged: 5,
            whole: 6,
        };
        let mut bytes: Vec<u8> = Vec::new();
        let mut quiet = Vec::new();
        for (shape, handle, want_path) in cases {
            let before = rows8(shape, handles);
            let threads = rows8_threads(shape);
            let partial = partial8(shape, 7u8, 8u8);
            let path = fp8_paths(shape);
            assert_eq!(want_path, path);
            assert_eq!(
                path,
                attention(path, 7, 1, shape.paged, shape.join, false, Some(&mut quiet))
            );
            assert_eq!(
                path,
                attention(path, 7, 1, shape.paged, shape.join, true, Some(&mut bytes))
            );
            assert_eq!(handle, before);
            assert_eq!(before, rows8(shape, handles));
            assert_eq!(threads, rows8_threads(shape));
            assert_eq!(if shape.w2 || shape.mt2 { 128 } else { 256 }, threads);
            assert_eq!(if shape.paged { 7 } else { 8 }, partial);
        }
        assert!(quiet.is_empty());
        let text = std::str::from_utf8(&bytes).expect("utf8");
        assert_eq!(7, count(text, "TF_EXPLAIN qwen_cuda_attention"));
        assert!(text.contains("tf_q35_attn_rows8_w2_whole"));
        assert!(text.contains("format=5"));
        assert!(text.contains("W2: opt-in, SM, layout, rows or context not qualified"));
    }
}
