//! The CUDA Qwen3.5 family's refusals in words: its open's, then a running
//! engine's requests'.
//!
//! Port of `zig/src/families/qwen3_5/cuda_native_explain.zig` (48 lines).
//! Distinct from [`crate::cuda_explain`] (the TF_EXPLAIN decision reporter).
//! Upstream matches Zig's flat `anyerror` names; this port takes the error
//! name string (the same convention as `kolibri1::native::explain`). The
//! `decide.explain` delegation (`cuda_decide.zig:59`) and the `sm110_modes`
//! delegation (`cuda_sm110_modes.zig:79`, ported as
//! [`crate::cuda_sm110::explain`]) are kept here so the wording is complete.
//!
//! No upstream `native_explain_test.zig` exists; the walks of `cuda_solo.zig`
//! (`:54`, `:62`) and `cuda_request_starts_test.zig` (`:45`) that call this
//! function are mirrored below, plus a port-added walk over every wording.

use crate::cuda_sm110::{self, Sm110Error};

/// `explain()` words open refusals too (`cuda_native.zig:78  pub const
/// explains_open`).
pub const EXPLAINS_OPEN: bool = true;

/// `cuda_decide.zig:59  pub fn explain` (its 28 named refusals).
fn decide_explain(err: &str) -> Option<&'static str> {
    Some(match err {
        "SenseNovaVision" => {
            "SenseNova Loop supports text only; image input and --vision are not supported"
        }
        "LoopTapInsideMhc" => {
            "this drafter taps inside an mHC block before its streams merge into a hidden row; select a single-execution layer at the block exit or outside it"
        }
        "SenseNovaDrafter" => {
            "--drafter: SenseNova Loop drafts with its MTP head only; pass --drafter mtp"
        }
        "NoLoopMtpFile" => {
            "--drafter: no MTP file found; expected <dir>/mtp.safetensors or <dir>/mtp/*.safetensors"
        }
        "SenseNovaLearning" => "SenseNova Loop does not support learning or training",
        "SenseNovaRanks" => {
            "SenseNova Loop does not support pipeline stages or tensor-parallel ranks"
        }
        "UnsupportedSenseNovaMhc" => {
            "SenseNova mHC requires 2 streams, fixed_identity false, at most 1000 iterations and a pre_scale that fits FP32"
        }
        "SenseNovaPocket" => "SenseNova Loop CUDA does not support learned pocket shards",
        "SenseNovaMoe" => "SenseNova Loop CUDA does not support MoE checkpoints",
        "SenseNovaMtp" => {
            "SenseNova Loop CUDA does not support MTP layers in the target configuration"
        }
        "SenseNovaPrecision" => "SenseNova Loop requires BF16 prompts and KV caches",
        "BadLoops" => "--loops: SenseNova Loop accepts a count from 1 to 4",
        "BadLoopConfig" => "invalid SenseNova Loop or mHC configuration",
        "ScheduleTooLarge" => "SenseNova Loop execution schedule is too large",
        "QwenBf16DecisionOnly" => {
            "BF16 Qwen3.5 serves as a decision backbone only: this checkpoint has no joint_head_config.json"
        }
        "QwenHeadNeedsBf16" => {
            "the joint schema head needs the BF16 checkpoint: this one is quantized"
        }
        "QwenJointTied" => {
            "the joint schema head is qualified on untied BF16 checkpoints: this one ties its head to the embedding (tie_word_embeddings)"
        }
        "QwenBf16Drafter" => {
            "--drafter: a BF16 Qwen3.5 decision backbone drafts nothing; serve without --drafter"
        }
        "QwenBf16Slide" => {
            "--slide: a BF16 Qwen3.5 decision backbone does not learn; serve without --slide"
        }
        "QwenBf16Vision" => {
            "--vision: a BF16 Qwen3.5 decision backbone reads text records only; serve without --vision"
        }
        "QwenBf16Kv8" => {
            "--kv-cache fp8: the joint schema head is qualified on bf16 caches only; serve without it"
        }
        "QwenBf16PromptInt8" => {
            "--prompt-precision int8: the joint schema head is qualified on bf16 prompts only; serve without it"
        }
        "QwenBf16ChatTower" => {
            "a BF16 Qwen3.5 checkpoint without a joint head serves image chat, and the CUDA tower cannot read its image tower"
        }
        "QwenBf16ChatDrafter" => {
            "--drafter: a BF16 Qwen3.5 image checkpoint drafts from its own replies; serve without --drafter"
        }
        "QwenBf16ChatSlide" => {
            "--slide: a BF16 Qwen3.5 image checkpoint does not learn; serve without --slide"
        }
        "QwenBf16ChatKv8" => {
            "--kv-cache fp8: a BF16 Qwen3.5 image checkpoint is qualified on bf16 caches only; serve without it"
        }
        "QwenBf16ChatPromptInt8" => {
            "--prompt-precision int8: a BF16 Qwen3.5 image checkpoint is qualified on bf16 prompts only; serve without it"
        }
        "QwenJointPages" => {
            "TF_QWEN_KV_PAGES: the joint schema head plans a window a stream; unset it"
        }
        _ => return None,
    })
}

/// `cuda_sm110_modes.zig:79  pub fn explain` over the ported enum.
fn sm110_explain(err: &str) -> Option<&'static str> {
    let err = match err {
        "Sm110ProductDrafter" => Sm110Error::ProductDrafter,
        "QwenSm110SlideUnqualified" => Sm110Error::SlideUnqualified,
        "QwenSm110DspineUnqualified" => Sm110Error::DspineUnqualified,
        "QwenSm110DspineWindowUnqualified" => Sm110Error::DspineWindowUnqualified,
        "QwenSm110Fp8KvUnqualified" => Sm110Error::Fp8KvUnqualified,
        "QwenSm110Int8PromptUnqualified" => Sm110Error::Int8PromptUnqualified,
        "QwenSm110RopeYarnUnqualified" => Sm110Error::RopeYarnUnqualified,
        "QwenSm110KvPagesUnqualified" => Sm110Error::KvPagesUnqualified,
        "QwenSm110KvPagesAllUnqualified" => Sm110Error::KvPagesAllUnqualified,
        "QwenSm110KvShareUnqualified" => Sm110Error::KvShareUnqualified,
        "QwenSm110RequestStartsUnqualified" => Sm110Error::RequestStartsUnqualified,
        "QwenSm110KvPageTestUnqualified" => Sm110Error::KvPageTestUnqualified,
        "QwenSm110KeepLateUnqualified" => Sm110Error::KeepLateUnqualified,
        "QwenSm110NoTreesUnqualified" => Sm110Error::NoTreesUnqualified,
        "QwenSm110DraftNodesUnqualified" => Sm110Error::DraftNodesUnqualified,
        _ => return None,
    };
    cuda_sm110::explain(err)
}

/// The open-time switch (`cuda_native_explain.zig:8-29`).
fn open_explain(err: &str) -> Option<&'static str> {
    Some(match err {
        "NoQwenVision" => {
            "--vision: this checkpoint has no image tower (no vision_config): serve it without --vision"
        }
        "QwenPagesNoLearner" => {
            "TF_QWEN_KV_PAGES: the learner reads whole windows, not pages; drop --slide or unset it"
        }
        "QwenRequestStartsWithSharedKv" => {
            "TF_QWEN_REQUEST_STARTS=1 cannot be used with TF_QWEN_KV_SHARE above 0; unset request starts or disable shared KV"
        }
        "QwenShareNeedsPages" => {
            "TF_QWEN_KV_SHARE keeps prompts as pool pages: set TF_QWEN_KV_PAGES to a positive page size"
        }
        "BadQwenKvShare" => {
            "TF_QWEN_KV_SHARE takes the most recurrent-state snapshots the prompt cache keeps (0 or unset: off)"
        }
        "QwenYarnNoLearner" => {
            "--slide: the learner's attention ropes without YaRN; serve without --slide, or without --rope-yarn and a YaRN config"
        }
        "BadChunkSolo" => "TF_QWEN35_CHUNK_SOLO: a solo prompt pass's rows, 4096 (off) or 8192",
        "QwenSoloStage" => {
            "TF_QWEN35_CHUNK_SOLO: a pipeline stage runs 4096-row prompt chunks; unset it on stages"
        }
        "BadQwenKvPages" => {
            "TF_QWEN_KV_PAGES takes the positions a page holds (a whole number; 0 or unset: a window each)"
        }
        "QwenKvHostShare" => {
            "TF_QWEN_KV_HOST uses the host prompt cache, not shared KV snapshots: unset TF_QWEN_KV_SHARE"
        }
        "QwenKvHostCap" => {
            "TF_QWEN_KV_HOST_GIB is below one full KV window including lookahead; raise the cap or lower --context"
        }
        "QwenKvHostNeedsPagedEngine" => {
            "TF_QWEN_KV_HOST requires TF_QWEN_KV_PAGES_ALL=1 for its single paged stream"
        }
        "QwenKvHostIntegrated" => {
            "TF_QWEN_KV_HOST requires a discrete GPU; integrated host and device memory share one pool"
        }
        "QwenKvHostAllocation" => {
            "TF_QWEN_KV_HOST could not allocate pinned host KV pages; lower --context or free pinned memory"
        }
        "QwenKvHostMapping" => "TF_QWEN_KV_HOST could not map pinned KV pages into device memory",
        "QwenKvHostRunAllocation" => {
            "TF_QWEN_KV_HOST could not allocate its device state run; lower --context or free device memory"
        }
        "QwenKvHostParallel" => "TF_QWEN_KV_HOST supports one stream: set --parallel 1",
        "QwenKvHostNeedsPages" => {
            "TF_QWEN_KV_HOST keeps the KV pages in pinned host memory: set TF_QWEN_KV_PAGES (with TF_QWEN_KV_PAGES_ALL=1 for a single stream) so there are pages to place"
        }
        "UnsupportedQwenVision" => {
            "--vision: this checkpoint's image tower or text M-RoPE is not one the CUDA engine reads"
        }
        _ => return None,
    })
}

/// A request this engine refuses, in words, or with no engine (`None`) its
/// open; `None`: none of its own.
///
/// Upstream: `cuda_native_explain.zig:6  pub fn explain`.
#[must_use]
pub fn explain(ctx: Option<&()>, err: &str) -> Option<&'static str> {
    if ctx.is_none() {
        if let Some(why) = decide_explain(err) {
            return Some(why);
        }
        if let Some(why) = open_explain(err) {
            return Some(why);
        }
        return sm110_explain(err);
    }
    match err {
        "SenseNovaDrafter" | "NoLoopMtpFile" | "LoopTapInsideMhc" => decide_explain(err),
        "InvalidQwenPrompt" => Some(
            "the prompt and its reply exceed this server's context window: shorten it or lower max_tokens",
        ),
        "MtpDoesNotFit" => Some(
            "the MTP drafter's resident weights, conversion staging, scratch, and calibration context exceed the remaining CUDA budget; free device memory or lower --context",
        ),
        "MtpMemorySizeOverflow" => Some(
            "the MTP drafter's CUDA allocation estimate overflowed; this checkpoint geometry cannot be admitted safely",
        ),
        "UnsupportedMtpGeometry" => Some(
            "the MTP drafter's geometry is outside the CUDA kernel's supported allocation and index limits",
        ),
        "UnsupportedDrafterFormat" => Some(
            "the drafter directory has neither a DFlash2 configuration nor a compatible MTP head",
        ),
        "UnsupportedMtpWeightFormat" => Some(
            "this MTP format is unsupported for the target; dense MTP must be indexed BF16, while standalone affine-4 is routed-only",
        ),
        "MtpBudgetUnavailable" => Some(
            "cannot determine the remaining CUDA memory before loading the MTP drafter; refusing the allocation",
        ),
        "BadImagePlaceholders" => Some("the image placeholders do not match the prepared images"),
        "BadImageGrid" | "BadImagePatches" => {
            Some("an image's patches do not fit the vision tower")
        }
        "QwenServedWithoutVision" => Some("image inputs need the server started with --vision"),
        "OutOfMemory" => Some(
            "the GPU had no memory left for this request's caches: retry once another request ends",
        ),
        "ScratchCapacityExceeded" => Some(
            "this forward exceeds the Qwen3.5 CUDA scratch rows reserved at startup; restart with a larger --context",
        ),
        "PromptInt8CapacityExceeded" => Some(
            "this prompt exceeds the Qwen3.5 INT8 workspace reserved at startup; restart with a larger --context",
        ),
        "ScratchGrowFailed" => Some(
            "the GPU could not allocate the Qwen3.5 CUDA scratch workspace during startup; lower --context and restart",
        ),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `cuda_solo.zig:54`'s exact `BadChunkSolo` wording and `:62`'s
    /// `QwenSoloStage` presence check.
    #[test]
    fn solo_refusals_are_worded() {
        assert_eq!(
            Some("TF_QWEN35_CHUNK_SOLO: a solo prompt pass's rows, 4096 (off) or 8192"),
            explain(None, "BadChunkSolo")
        );
        assert_eq!(
            Some(
                "TF_QWEN35_CHUNK_SOLO: a pipeline stage runs 4096-row prompt chunks; unset it on stages"
            ),
            explain(None, "QwenSoloStage")
        );
    }

    /// Mirrors the named-refusal assertions of `cuda_request_starts_test.zig:45`:
    /// the reason names both `TF_QWEN_REQUEST_STARTS=1` and `TF_QWEN_KV_SHARE`.
    #[test]
    fn request_starts_shared_kv_refusal_names_both_switches() {
        let reason = explain(None, "QwenRequestStartsWithSharedKv").unwrap();
        assert!(reason.contains("TF_QWEN_REQUEST_STARTS=1"));
        assert!(reason.contains("TF_QWEN_KV_SHARE"));
    }

    /// Mirrors the explain assertions of `cuda_decide.zig:114`/`:129`/`:148`/`:167`
    /// and the SM110 explain presence check (`cuda_sm110_modes.zig:127`).
    #[test]
    fn decide_and_sm110_refusals_reach_their_words_through_open() {
        assert_eq!(
            Some(
                "BF16 Qwen3.5 serves as a decision backbone only: this checkpoint has no joint_head_config.json"
            ),
            explain(None, "QwenBf16DecisionOnly")
        );
        for err in [
            "QwenHeadNeedsBf16",
            "QwenBf16Drafter",
            "QwenJointPages",
            "QwenBf16ChatDrafter",
            "QwenBf16ChatSlide",
            "QwenBf16ChatKv8",
            "QwenBf16ChatPromptInt8",
            "SenseNovaVision",
            "LoopTapInsideMhc",
        ] {
            assert!(explain(None, err).is_some(), "{err}");
        }
        assert!(
            !explain(None, "QwenBf16ChatTower")
                .unwrap()
                .starts_with("--")
        );
        assert!(
            explain(None, "QwenJointTied")
                .unwrap()
                .starts_with("the joint schema head is qualified on untied")
        );
        for err in [
            "Sm110ProductDrafter",
            "QwenSm110SlideUnqualified",
            "QwenSm110DspineUnqualified",
            "QwenSm110DspineWindowUnqualified",
            "QwenSm110Fp8KvUnqualified",
            "QwenSm110Int8PromptUnqualified",
            "QwenSm110RopeYarnUnqualified",
            "QwenSm110KvPagesUnqualified",
            "QwenSm110KvPagesAllUnqualified",
            "QwenSm110KvShareUnqualified",
            "QwenSm110RequestStartsUnqualified",
            "QwenSm110KvPageTestUnqualified",
            "QwenSm110KeepLateUnqualified",
            "QwenSm110NoTreesUnqualified",
            "QwenSm110DraftNodesUnqualified",
        ] {
            assert!(explain(None, err).unwrap().contains("sm_110"), "{err}");
        }
    }

    /// Port-added: every own open and engine refusal is worded in its context,
    /// open-only names stay out of the engine context, and unknown names are
    /// left to the server.
    #[test]
    fn port_added_every_wording_and_context_gate() {
        let open = [
            "NoQwenVision",
            "QwenPagesNoLearner",
            "QwenRequestStartsWithSharedKv",
            "QwenShareNeedsPages",
            "BadQwenKvShare",
            "QwenYarnNoLearner",
            "BadChunkSolo",
            "QwenSoloStage",
            "BadQwenKvPages",
            "QwenKvHostShare",
            "QwenKvHostCap",
            "QwenKvHostNeedsPagedEngine",
            "QwenKvHostIntegrated",
            "QwenKvHostAllocation",
            "QwenKvHostMapping",
            "QwenKvHostRunAllocation",
            "QwenKvHostParallel",
            "QwenKvHostNeedsPages",
            "UnsupportedQwenVision",
        ];
        for name in open {
            assert!(explain(None, name).is_some(), "{name}");
            assert_eq!(None, explain(Some(&()), name), "{name}");
        }
        let engine = [
            "SenseNovaDrafter",
            "NoLoopMtpFile",
            "LoopTapInsideMhc",
            "InvalidQwenPrompt",
            "MtpDoesNotFit",
            "MtpMemorySizeOverflow",
            "UnsupportedMtpGeometry",
            "UnsupportedDrafterFormat",
            "UnsupportedMtpWeightFormat",
            "MtpBudgetUnavailable",
            "BadImagePlaceholders",
            "BadImageGrid",
            "BadImagePatches",
            "QwenServedWithoutVision",
            "OutOfMemory",
            "ScratchCapacityExceeded",
            "PromptInt8CapacityExceeded",
            "ScratchGrowFailed",
        ];
        for name in engine {
            assert!(explain(Some(&()), name).is_some(), "{name}");
        }
        assert!(explain(Some(&()), "BadChunkSolo").is_none());
        assert!(explain(None, "MtpDoesNotFit").is_none());
        assert_eq!(None, explain(None, "NoSuchQwenError"));
        assert_eq!(None, explain(Some(&()), "NoSuchQwenError"));
        assert_eq!(
            Some("an image's patches do not fit the vision tower"),
            explain(Some(&()), "BadImagePatches")
        );
        assert_eq!(
            Some("TF_QWEN_KV_HOST supports one stream: set --parallel 1"),
            explain(None, "QwenKvHostParallel")
        );
        const { assert!(EXPLAINS_OPEN) };
    }
}
