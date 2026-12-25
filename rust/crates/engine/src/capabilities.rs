//! Public per-model flags use the same reader as request admission, without
//! exposing callback payloads.
//!
//! Port of `zig/src/core/engine_capabilities.zig` (65 lines). Zig's comptime
//! `@field` lookup is a `match` over [`Capability`], which keeps every flag
//! mapped exhaustively. The Rust `Info` carries the flags and optional feature
//! seams that this crate defines; `read` asks only whether an optional payload
//! is present.

use crate::engine::Info;

macro_rules! capabilities {
    ($($variant:ident),* $(,)?) => {
        /// One public per-model flag or optional feature capability.
        ///
        /// Upstream: `engine_capabilities.zig:4  pub const Capability = enum { ... }`.
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
        pub enum Capability {
            $($variant,)*
        }

        impl Capability {
            /// Every capability, in upstream's declaration order.
            pub const ALL: &'static [Capability] = &[$(Capability::$variant,)*];
        }
    };
}

capabilities! {
    TextGeneration,
    ContextFitted,
    CallGates,
    LoopGuard,
    ThinkingBudget,
    Reasoning,
    ReasoningOptional,
    AnswerLimit,
    Structures,
    Logprobs,
    Penalties,
    PromptLogprobs,
    PromptCache,
    CacheSalt,
    WarmTurns,
    PlainOnly,
    Decides,
    Pictures,
    Video,
    GreedyOnly,
    SlideConversations,
    FoldedMemory,
    PocketUsage,
    Vision,
    Speech,
    Embeddings,
    Readouts,
    Rerank,
    ThinkingSwitch,
    ThinkingApplicable,
}

/// Read one capability from `info`; booleans report their value and optional
/// user features report presence without reading their payload.
///
/// Upstream: `engine_capabilities.zig:37  pub inline fn read`.
pub fn read(info: &Info, capability: Capability) -> bool {
    match capability {
        Capability::TextGeneration => info.text_generation,
        Capability::ContextFitted => info.context_fitted,
        Capability::CallGates => info.call_gates,
        Capability::LoopGuard => info.loop_guard,
        Capability::ThinkingBudget => info.thinking_budget,
        Capability::Reasoning => info.reasoning,
        Capability::ReasoningOptional => info.reasoning_optional,
        Capability::AnswerLimit => info.answer_limit,
        Capability::Structures => info.structures,
        Capability::Logprobs => info.logprobs,
        Capability::Penalties => info.penalties,
        Capability::PromptLogprobs => info.prompt_logprobs,
        Capability::PromptCache => info.prompt_cache,
        Capability::CacheSalt => info.cache_salt,
        Capability::WarmTurns => info.warm_turns,
        Capability::PlainOnly => info.plain_only,
        Capability::Decides => info.decides,
        Capability::Pictures => info.pictures,
        Capability::Video => info.video.is_some(),
        Capability::GreedyOnly => info.greedy_only,
        Capability::SlideConversations => info.slide_conversations,
        Capability::FoldedMemory => info.folded_memory,
        Capability::PocketUsage => info.pocket_usage,
        Capability::Vision => info.vision.is_some(),
        Capability::Speech => info.speech.is_some(),
        Capability::Embeddings => info.embeddings.is_some(),
        Capability::Readouts => info.readouts.is_some(),
        Capability::Rerank => info.rerank.is_some(),
        Capability::ThinkingSwitch => info.thinking_switch,
        Capability::ThinkingApplicable => info.thinking_applicable,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::{Feature, Rerank, SpeechInfo};
    use crate::video::VideoInfo;
    use crate::vision::{PrepareError, PreparedImage, Vision};
    use std::sync::Arc;

    type BoolField = (Capability, fn(&Info) -> bool, fn(&mut Info, bool));

    /// Every boolean flag of `Info`, its capability and its field accessors.
    /// Upstream walks `Info`'s fields at comptime; Rust has no struct
    /// reflection, so this table plus the exhaustive destructuring guard below
    /// stand in for that walk.
    fn info_bool_fields() -> [BoolField; 24] {
        [
            (Capability::TextGeneration, |i| i.text_generation, |i, v| i.text_generation = v),
            (Capability::ContextFitted, |i| i.context_fitted, |i, v| i.context_fitted = v),
            (Capability::CallGates, |i| i.call_gates, |i, v| i.call_gates = v),
            (Capability::LoopGuard, |i| i.loop_guard, |i, v| i.loop_guard = v),
            (Capability::ThinkingBudget, |i| i.thinking_budget, |i, v| i.thinking_budget = v),
            (Capability::Reasoning, |i| i.reasoning, |i, v| i.reasoning = v),
            (Capability::ReasoningOptional, |i| i.reasoning_optional, |i, v| i.reasoning_optional = v),
            (Capability::AnswerLimit, |i| i.answer_limit, |i, v| i.answer_limit = v),
            (Capability::Structures, |i| i.structures, |i, v| i.structures = v),
            (Capability::Logprobs, |i| i.logprobs, |i, v| i.logprobs = v),
            (Capability::Penalties, |i| i.penalties, |i, v| i.penalties = v),
            (Capability::PromptLogprobs, |i| i.prompt_logprobs, |i, v| i.prompt_logprobs = v),
            (Capability::PromptCache, |i| i.prompt_cache, |i, v| i.prompt_cache = v),
            (Capability::CacheSalt, |i| i.cache_salt, |i, v| i.cache_salt = v),
            (Capability::WarmTurns, |i| i.warm_turns, |i, v| i.warm_turns = v),
            (Capability::PlainOnly, |i| i.plain_only, |i, v| i.plain_only = v),
            (Capability::Decides, |i| i.decides, |i, v| i.decides = v),
            (Capability::Pictures, |i| i.pictures, |i, v| i.pictures = v),
            (Capability::GreedyOnly, |i| i.greedy_only, |i, v| i.greedy_only = v),
            (
                Capability::SlideConversations,
                |i| i.slide_conversations,
                |i, v| i.slide_conversations = v,
            ),
            (Capability::FoldedMemory, |i| i.folded_memory, |i, v| i.folded_memory = v),
            (Capability::PocketUsage, |i| i.pocket_usage, |i, v| i.pocket_usage = v),
            (Capability::ThinkingSwitch, |i| i.thinking_switch, |i, v| i.thinking_switch = v),
            (
                Capability::ThinkingApplicable,
                |i| i.thinking_applicable,
                |i, v| i.thinking_applicable = v,
            ),
        ]
    }

    /// Compile-time coverage guard: adding an `Info` field breaks this
    /// destructuring until it is classified here (a capability, an optional
    /// feature or an extra like `image`).
    fn info_fields_are_accounted_for(info: Info) {
        let Info {
            draft_kv: _,
            benchmark_ranks: _,
            benchmark_group: _,
            name: _,
            lanes: _,
            text_generation: _,
            context_window: _,
            reported_context_window: _,
            context_fitted: _,
            call_gates: _,
            loop_guard: _,
            thinking_budget: _,
            reasoning: _,
            reasoning_optional: _,
            thinking_switch: _,
            thinking_applicable: _,
            answer_limit: _,
            pocket_usage: _,
            structures: _,
            logprobs: _,
            penalties: _,
            prompt_logprobs: _,
            prefill_step: _,
            prefill_min_chunk: _,
            prompt_cache: _,
            cache_salt: _,
            prompt_cache_capacity: _,
            policy: _,
            cuda_pool_after_warmup: _,
            warm_turns: _,
            structured_states: _,
            plain_only: _,
            draft_sources: _,
            decides: _,
            pictures: _,
            greedy_only: _,
            slide_conversations: _,
            folded_memory: _,
            embeddings: _,
            readouts: _,
            speech: _,
            ocr: _,
            rerank: _,
            image: _,
            video: _,
            vision: _,
            audio: _,
            startup: _,
            prompt_cache_plan: _,
            decode_share: _,
            default_decode_share: _,
            admit: _,
            ledger: _,
            witness: _,
        } = info;
    }

    const PRESENCE: [Capability; 6] = [
        Capability::Vision,
        Capability::Speech,
        Capability::Embeddings,
        Capability::Readouts,
        Capability::Rerank,
        Capability::Video,
    ];

    /// Upstream: `engine_capabilities.zig:42  test "engine capability reader:
    /// every Info boolean is published from its actual value"`.
    #[test]
    fn engine_capability_reader_every_info_boolean_is_published_from_its_actual_value() {
        info_fields_are_accounted_for(Info::default());
        let fields = info_bool_fields();
        for cap in Capability::ALL {
            let is_bool = fields.iter().any(|(candidate, _, _)| candidate == cap);
            let is_presence = PRESENCE.contains(cap);
            assert!(
                is_bool != is_presence,
                "{cap:?} must be either a boolean flag or an optional feature"
            );
        }
        for (cap, get, set) in fields {
            let mut info = Info::default();
            set(&mut info, false);
            assert!(!read(&info, cap), "{cap:?} must follow false");
            assert!(!info.capability(cap), "{cap:?} must follow false");
            set(&mut info, true);
            assert!(get(&info), "{cap:?} must read its field");
            assert!(read(&info, cap), "{cap:?} must follow true");
            assert!(info.capability(cap), "{cap:?} must follow true");
        }
        // Upstream's defaulted-true flags stay true on a default Info.
        let defaults = Info::default();
        assert!(defaults.capability(Capability::TextGeneration));
        assert!(defaults.capability(Capability::ThinkingBudget));
        assert!(defaults.capability(Capability::Reasoning));
    }

    struct DummyVision;

    impl Vision for DummyVision {
        fn prepare(&self, _bytes: &[u8], _max_tokens: u32) -> Result<PreparedImage, PrepareError> {
            unreachable!("capability presence must not read the payload")
        }

        fn image_token(&self) -> u32 {
            unreachable!("capability presence must not read the payload")
        }

        fn image_tokens(&self) -> u32 {
            unreachable!("capability presence must not read the payload")
        }

        fn max_images(&self) -> u32 {
            unreachable!("capability presence must not read the payload")
        }
    }

    /// Upstream: `engine_capabilities.zig:54  test "engine capability reader:
    /// optional user features expose presence without reading their payload"`.
    #[test]
    fn engine_capability_reader_optional_user_features_expose_presence_without_reading_their_payload()
    {
        let mut info = Info::default();
        for cap in PRESENCE {
            assert!(!info.capability(cap), "{cap:?} must be absent by default");
        }
        info.vision = Some(Arc::new(DummyVision));
        info.speech = Some(SpeechInfo {
            sample_rate: 24_000,
            frame_length: 480,
            max_frames: 1024,
            max_prompt_tokens: 512,
        });
        info.embeddings = Some(Feature::new(()));
        info.readouts = Some(Feature::new(()));
        info.rerank = Some(Rerank { yes: 1, no: 2 });
        info.video = Some(VideoInfo {
            max_width: 16,
            max_height: 16,
            min_frames: 1,
            max_frames: 1,
            frame_stride: 1,
            frame_offset: 0,
            min_fps: 1.0,
            max_fps: 1.0,
            max_pixel_frames: 256,
            max_prompt_tokens: 1,
            max_negative_tokens: 0,
            progress: false,
            loras: false,
            image_to_video: false,
        });
        for cap in PRESENCE {
            assert!(info.capability(cap), "{cap:?} must report presence");
            assert!(read(&info, cap), "{cap:?} must report presence");
        }
    }
}
