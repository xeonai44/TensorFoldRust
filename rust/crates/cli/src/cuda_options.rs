//! A CUDA family's options from the serve flags it takes: its ranks, images and videos, NVFP4 precision and fp8 caches.
//!
//! Port of `zig/src/native/cuda_options.zig` (162 lines). Zig's
//! `@hasField(F.Options, ...)` becomes [`Decl`]'s declaration record and the
//! per-family options struct ([`Options`]) is one record whose declared fields
//! alone are written.

use tensorfold_engine::open::{EmbeddingResidency, Open, Precision};

/// Which optional fields a family's `Options` accepts (`@hasField` in upstream).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Decl {
    pub slide_forget: bool,
    pub mtp_drafts: bool,
    pub mtp_confidence: bool,
    pub lanes: bool,
    pub lanes_fixed: bool,
    pub one_stream: bool,
    pub rank: bool,
    pub launch_from: bool,
    pub vision: bool,
    pub default_image_tokens: Option<u32>,
    pub vision_video_tokens: bool,
    pub vision_max_videos: bool,
    pub vision_max_frames: bool,
    /// None: no `precision` field; FullOnly: `{ full }`; Both: `{ checkpoint, full }`.
    pub precision: PrecisionSupport,
    pub embedding_residency: bool,
    pub embedding_residency_explicit: bool,
    pub drafter: bool,
    pub drafter_bits: bool,
    pub rope_yarn: bool,
    pub kv8: bool,
    pub prompt_int8: bool,
    pub loops: bool,
    pub variant: bool,
    pub learn_conversations: bool,
}

impl Decl {
    pub const NONE: Decl = Decl {
        slide_forget: false,
        mtp_drafts: false,
        mtp_confidence: false,
        lanes: false,
        lanes_fixed: false,
        one_stream: false,
        rank: false,
        launch_from: false,
        vision: false,
        default_image_tokens: None,
        vision_video_tokens: false,
        vision_max_videos: false,
        vision_max_frames: false,
        precision: PrecisionSupport::None,
        embedding_residency: false,
        embedding_residency_explicit: false,
        drafter: false,
        drafter_bits: false,
        rope_yarn: false,
        kv8: false,
        prompt_int8: false,
        loops: false,
        variant: false,
        learn_conversations: false,
    };
}

/// The precision field a family declares.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PrecisionSupport {
    #[default]
    None,
    FullOnly,
    Both,
}

/// The family's options record; fields are written only where `D::DECL` says.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Options {
    pub slide_forget: bool,
    pub drafts: bool,
    pub mtp_drafts: Option<u32>,
    pub mtp_confidence: Option<f64>,
    pub lanes: u32,
    pub lanes_fixed: bool,
    pub one_stream: bool,
    pub tp: u32,
    pub rank: u32,
    pub master: Option<String>,
    pub master_port: u16,
    pub launch_from: String,
    pub vision: Option<VisionOptions>,
    pub precision: Option<Precision>,
    pub embedding_residency: Option<EmbeddingResidency>,
    pub embedding_residency_explicit: bool,
    pub drafter: Option<String>,
    pub drafter_bits: u8,
    pub rope_yarn: Option<f64>,
    pub kv8: bool,
    pub prompt_int8: bool,
    pub loops: Option<u32>,
    pub variant: Option<String>,
    pub learn_conversations: bool,
}

/// The vision option shape (upstream's per-family `Vision` record).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VisionOptions {
    pub image_tokens: u32,
    pub max_images: u32,
    pub video_tokens: u32,
    pub max_videos: u32,
    pub max_frames: u32,
}

/// A CUDA family's options declaration (`comptime F`).
pub trait CudaOptionFamily {
    const DECL: Decl;
}

/// Upstream's default `drafts = true` for families' options.
pub fn default_options() -> Options {
    Options {
        drafts: true,
        drafter_bits: 4,
        ..Options::default()
    }
}

/// Sets what `o` asks of `F` in `opts`; false with `problem` set when F cannot take a flag given (--precision).
///
/// Upstream: `cuda_options.zig:6  pub fn set`.
#[must_use]
pub fn set<F: CudaOptionFamily>(
    o: &Open<'_>,
    opts: &mut Options,
    problem: &mut String,
) -> bool {
    let d = F::DECL;
    if d.slide_forget {
        opts.slide_forget = tensorfold_lanes::pocket_usage::enabled(o.slide, o.slide_forget);
    }
    if d.mtp_drafts {
        opts.mtp_drafts = o.mtp_drafts;
    }
    if d.mtp_confidence {
        opts.mtp_confidence = o.mtp_confidence;
    }
    if d.mtp_drafts && o.mtp_drafts == Some(0) {
        opts.drafts = false;
    }
    if d.lanes {
        opts.lanes = o.lanes;
    }
    if d.lanes_fixed {
        opts.lanes_fixed = o.lanes_fixed;
    }
    if d.one_stream {
        opts.one_stream = o.lanes == 1;
    }
    if d.rank {
        opts.tp = o.tp;
        opts.rank = o.rank;
        opts.master = if o.master.is_empty() { None } else { Some(o.master.to_string()) };
        opts.master_port = o.master_port;
    }
    if d.launch_from {
        opts.launch_from = o.launch_from.to_string();
    }
    if d.vision {
        if let Some(vo) = o.vision {
            opts.vision = Some(VisionOptions {
                image_tokens: if vo.image_tokens_set {
                    vo.image_tokens
                } else {
                    d.default_image_tokens.unwrap_or(vo.image_tokens)
                },
                max_images: vo.max_images,
                video_tokens: if d.vision_video_tokens { vo.video_tokens } else { 0 },
                max_videos: if d.vision_max_videos { vo.max_videos } else { 0 },
                max_frames: if d.vision_max_frames { vo.max_frames } else { 0 },
            });
        }
    }
    if let Some(p) = o.precision {
        match d.precision {
            PrecisionSupport::None => {
                problem.push_str(
                    "--precision: this CUDA family reads no NVFP4 checkpoint; serve it without --precision",
                );
                return false;
            }
            PrecisionSupport::FullOnly => {
                if p != Precision::Full {
                    problem.push_str(
                        "--precision: unknown value for this CUDA family; serve without --precision or with --precision full",
                    );
                    return false;
                }
                opts.precision = Some(p);
            }
            PrecisionSupport::Both => opts.precision = Some(p),
        }
    }
    if let Some(p) = o.embedding_residency {
        if d.embedding_residency {
            opts.embedding_residency = Some(p);
        } else {
            problem.push_str(
                "--embedding-residency: this CUDA family does not support mapped host embedding rows",
            );
            return false;
        }
    }
    if d.embedding_residency_explicit {
        opts.embedding_residency_explicit = o.embedding_residency.is_some();
    }
    if d.drafter {
        opts.drafter = o.drafter.map(str::to_string);
    }
    if d.drafter_bits {
        opts.drafter_bits = o.drafter_bits;
    }
    if d.rope_yarn {
        opts.rope_yarn = o.rope_yarn;
    }
    if d.kv8 {
        opts.kv8 = o.kv8;
    }
    if d.prompt_int8 {
        opts.prompt_int8 = o.prompt_int8;
    }
    if d.loops {
        opts.loops = o.loops;
    }
    if d.variant {
        opts.variant = o.variant.map(str::to_string);
    }
    if d.learn_conversations {
        opts.learn_conversations = o.learn_conversations;
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensorfold_engine::open::Open;

    fn open<'a>(model_type: &'a str) -> Open<'a> {
        Open::new(std::path::Path::new("d"), model_type)
    }

    /// Upstream: `cuda_options.zig` "mtp policy: native options forward positive controls and preserve the explicit zero switch".
    #[test]
    fn mtp_policy_native_options_forward_positive_controls_and_preserve_the_explicit_zero_switch() {
        struct F;
        impl CudaOptionFamily for F {
            const DECL: Decl = Decl {
                mtp_drafts: true,
                mtp_confidence: true,
                ..Decl::NONE
            };
        }
        let mut opts = default_options();
        let mut why = String::new();
        let mut o = open("nemotron_h");
        o.mtp_drafts = Some(2);
        o.mtp_confidence = Some(0.5);
        assert!(set::<F>(&o, &mut opts, &mut why));
        assert_eq!(opts.mtp_drafts, Some(2));
        assert_eq!(opts.mtp_confidence, Some(0.5));
        assert!(opts.drafts);
        let mut opts = default_options();
        let mut o = open("nemotron_h");
        o.mtp_drafts = Some(0);
        assert!(set::<F>(&o, &mut opts, &mut why));
        assert!(!opts.drafts);
    }

    /// Upstream: `cuda_options.zig` "native family options forward lane counts and fixedness only when declared".
    #[test]
    fn native_family_options_forward_lane_counts_and_fixedness_only_when_declared() {
        struct Counted;
        impl CudaOptionFamily for Counted {
            const DECL: Decl = Decl { lanes: true, ..Decl::NONE };
        }
        struct Fixed;
        impl CudaOptionFamily for Fixed {
            const DECL: Decl = Decl { lanes: true, lanes_fixed: true, ..Decl::NONE };
        }
        let mut why = String::new();
        let mut counted = default_options();
        let mut fixed = default_options();
        let mut request = open("kolibri1");
        request.lanes = 7;
        request.lanes_fixed = true;
        assert!(set::<Counted>(&request, &mut counted, &mut why));
        assert!(set::<Fixed>(&request, &mut fixed, &mut why));
        assert_eq!(counted.lanes, 7);
        assert_eq!(fixed.lanes, 7);
        assert!(fixed.lanes_fixed);
    }

    /// Upstream: `cuda_options.zig` "prompt precision: family options receive both explicit int8 and default bf16".
    #[test]
    fn prompt_precision_family_options_receive_both_explicit_int8_and_default_bf16() {
        struct F;
        impl CudaOptionFamily for F {
            const DECL: Decl = Decl { prompt_int8: true, ..Decl::NONE };
        }
        let mut why = String::new();
        let mut opts = Options { prompt_int8: true, ..default_options() };
        for on in [false, true, false] {
            let mut o = open("qwen3_5");
            o.prompt_int8 = on;
            assert!(set::<F>(&o, &mut opts, &mut why));
            assert_eq!(opts.prompt_int8, on);
        }
    }

    /// Upstream: `cuda_options.zig` "embedding residency is forwarded only to families that implement it".
    #[test]
    fn embedding_residency_is_forwarded_only_to_families_that_implement_it() {
        struct Supported;
        impl CudaOptionFamily for Supported {
            const DECL: Decl = Decl { embedding_residency: true, embedding_residency_explicit: true, ..Decl::NONE };
        }
        struct Unsupported;
        impl CudaOptionFamily for Unsupported {
            const DECL: Decl = Decl::NONE;
        }
        let mut supported = default_options();
        let mut unsupported = default_options();
        let mut why = String::new();
        let mut o = open("qwen3_5");
        o.embedding_residency = Some(EmbeddingResidency::Host);
        assert!(set::<Supported>(&o, &mut supported, &mut why));
        assert_eq!(supported.embedding_residency, Some(EmbeddingResidency::Host));
        assert!(supported.embedding_residency_explicit);
        supported = default_options();
        let o = open("qwen3_5");
        assert!(set::<Supported>(&o, &mut supported, &mut why));
        assert!(!supported.embedding_residency_explicit);
        let mut o = open("qwen3_5");
        o.embedding_residency = Some(EmbeddingResidency::Auto);
        assert!(set::<Supported>(&o, &mut supported, &mut why));
        assert!(supported.embedding_residency_explicit);
        let mut o = open("other");
        o.embedding_residency = Some(EmbeddingResidency::Host);
        assert!(!set::<Unsupported>(&o, &mut unsupported, &mut why));
        assert!(why.contains("does not support"));
    }

    /// Upstream: `cuda_options.zig` "full-only precision: checkpoint is unknown before a family can load or allocate".
    #[test]
    fn full_only_precision_checkpoint_is_unknown_before_a_family_can_load_or_allocate() {
        struct Full;
        impl CudaOptionFamily for Full {
            const DECL: Decl = Decl { precision: PrecisionSupport::FullOnly, ..Decl::NONE };
        }
        struct Both;
        impl CudaOptionFamily for Both {
            const DECL: Decl = Decl { precision: PrecisionSupport::Both, ..Decl::NONE };
        }
        let mut opts = default_options();
        let mut why = String::new();
        let mut o = open("qwen3_5");
        o.precision = Some(Precision::Full);
        assert!(set::<Full>(&o, &mut opts, &mut why));
        assert_eq!(opts.precision, Some(Precision::Full));
        let mut o = open("qwen3_5");
        o.precision = Some(Precision::Checkpoint);
        assert!(!set::<Full>(&o, &mut opts, &mut why));
        assert!(why.contains("unknown"));
        let mut existing = default_options();
        let mut o = open("nemotron_h");
        o.precision = Some(Precision::Checkpoint);
        assert!(set::<Both>(&o, &mut existing, &mut why));
        assert_eq!(existing.precision, Some(Precision::Checkpoint));
    }

    /// Upstream: `cuda_options.zig` "fact usage: native CUDA options require both slide and explicit forgetting".
    #[test]
    fn fact_usage_native_cuda_options_require_both_slide_and_explicit_forgetting() {
        struct F;
        impl CudaOptionFamily for F {
            const DECL: Decl = Decl { slide_forget: true, ..Decl::NONE };
        }
        for slide in [false, true] {
            for forget in [false, true] {
                let mut o = default_options();
                let mut why = String::new();
                let mut request = open("nemotron_h");
                request.slide = slide;
                request.slide_forget = forget;
                assert!(set::<F>(&request, &mut o, &mut why));
                assert_eq!(o.slide_forget, slide && forget);
                assert_eq!(
                    slide && forget,
                    tensorfold_lanes::pocket_usage::enabled(request.slide, request.slide_forget)
                );
            }
        }
    }
}
