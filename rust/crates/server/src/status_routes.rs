//! GET /health, /v1/models and one model's /v1/models/{id}, /metrics, and the
//! opt-in dashboard: the discovery and parked-view helpers.
//!
//! Port of `zig/src/server/status_routes.zig` (552 lines) and its
//! `input_types.zig` (28 lines). The axum routes live in `routes.rs`; this
//! module carries the pure model-value, capability, reasoning, parked-view and
//! median helpers the routes and tests share.

use crate::load_ledger::Snapshot;
use crate::metrics::{Histogram, BUCKETS};
use serde_json::{json, Map, Value};
use tensorfold_engine::engine::{Capability, Info};

/// What a served model takes as input, decided once at startup: /v1/models'
/// `input_types` and the refusals read it.
///
/// Upstream: `Inputs` (`input_types.zig:7`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Inputs {
    pub image: bool,
    pub video: bool,
    pub audio: bool,
}

impl Inputs {
    /// Images with --vision; videos when the model offers them and this
    /// server can decode them; audio with an encoder.
    ///
    /// Upstream: `Inputs.of` (`input_types.zig:12`).
    pub fn of(vision: Option<&std::sync::Arc<dyn tensorfold_engine::vision::Vision>>, video_decoder: bool, audio: bool) -> Inputs {
        let Some(vision) = vision else {
            return Inputs {
                audio,
                ..Inputs::default()
            };
        };
        Inputs {
            image: true,
            video: vision.video().is_some() && video_decoder,
            audio,
        }
    }

    /// `["text"]`, then "image", "video" and "audio" when taken, in that
    /// order.
    ///
    /// Upstream: `Inputs.value` (`input_types.zig:18`).
    pub fn value(self) -> Value {
        let mut out = vec![json!("text")];
        if self.image {
            out.push(json!("image"));
        }
        if self.video {
            out.push(json!("video"));
        }
        if self.audio {
            out.push(json!("audio"));
        }
        Value::Array(out)
    }
}

/// The capability tag name, as Zig's `@tagName` prints it.
///
/// Upstream: `Info.Capability` (`engine_capabilities.zig:4`).
pub fn capability_name(cap: Capability) -> &'static str {
    match cap {
        Capability::TextGeneration => "text_generation",
        Capability::ContextFitted => "context_fitted",
        Capability::CallGates => "call_gates",
        Capability::LoopGuard => "loop_guard",
        Capability::ThinkingBudget => "thinking_budget",
        Capability::Reasoning => "reasoning",
        Capability::ReasoningOptional => "reasoning_optional",
        Capability::AnswerLimit => "answer_limit",
        Capability::Structures => "structures",
        Capability::Logprobs => "logprobs",
        Capability::Penalties => "penalties",
        Capability::PromptLogprobs => "prompt_logprobs",
        Capability::PromptCache => "prompt_cache",
        Capability::CacheSalt => "cache_salt",
        Capability::WarmTurns => "warm_turns",
        Capability::PlainOnly => "plain_only",
        Capability::Decides => "decides",
        Capability::Pictures => "pictures",
        Capability::Video => "video",
        Capability::GreedyOnly => "greedy_only",
        Capability::SlideConversations => "slide_conversations",
        Capability::FoldedMemory => "folded_memory",
        Capability::PocketUsage => "pocket_usage",
        Capability::Vision => "vision",
        Capability::Speech => "speech",
        Capability::Embeddings => "embeddings",
        Capability::Readouts => "readouts",
        Capability::Rerank => "rerank",
        Capability::ThinkingSwitch => "thinking_switch",
        Capability::ThinkingApplicable => "thinking_applicable",
    }
}

/// `/v1/models`' `reasoning`: the thinking default and the template's levels.
///
/// Upstream: `reasoningValue` (status_routes.zig:178).
pub fn reasoning_value(
    enable: bool,
    switchable: bool,
    default: Option<&str>,
    levels: &[String],
) -> Value {
    let mut r = Map::new();
    r.insert("default_enabled".into(), json!(enable));
    if let Some(e) = default {
        r.insert("default_effort".into(), json!(e));
    }
    if !levels.is_empty() {
        let mut named: Vec<Value> = levels.iter().map(|l| json!(l)).collect();
        if switchable {
            named.push(json!("none"));
        }
        r.insert("supported_efforts".into(), Value::Array(named));
    }
    Value::Object(r)
}

/// Discovery extensions report the loaded engine's prompt-plus-reply limit;
/// zero leaves it unspecified.
///
/// Upstream: `modelValue` (status_routes.zig:133).
pub fn model_value(
    id: &str,
    info: &Info,
    created: i64,
    reasoning: Option<&Value>,
    inputs: Inputs,
) -> Value {
    let mut m = Map::new();
    m.insert("id".into(), json!(id));
    m.insert("object".into(), json!("model"));
    m.insert("created".into(), json!(created));
    m.insert("owned_by".into(), json!("tensorfold"));
    let mut capabilities = Map::new();
    for &cap in Capability::ALL {
        capabilities.insert(capability_name(cap).to_string(), json!(info.capability(cap)));
    }
    m.insert("capabilities".into(), Value::Object(capabilities));
    let window = info.reported_context_window.unwrap_or(info.context_window);
    if window > 0 {
        m.insert("context_length".into(), json!(window));
        m.insert("max_model_len".into(), json!(window));
    }
    if let Some(sp) = &info.speech {
        let speech = json!({
            "max_assembled_prompt_rows": sp.max_prompt_tokens,
            "max_generated_acoustic_frames": sp.max_frames,
            "sample_rate_hz": sp.sample_rate,
            "samples_per_acoustic_frame": sp.frame_length,
            "max_input_code_points": crate::speech::MAX_INPUT_CHARS,
        });
        m.insert("speech".into(), speech);
    }
    if info.capability(Capability::Reasoning) {
        if let Some(r) = reasoning {
            m.insert("reasoning".into(), r.clone());
        }
    }
    // last: the keys before it keep their order and bytes (#3004)
    m.insert("input_types".into(), inputs.value());
    Value::Object(m)
}

/// Whether the scrape reads the engine live: a parked ledger snapshot or an
/// unhealthy host takes the fallback body.
///
/// Upstream: `liveRead` (status_routes.zig:233). Rust's ported `Status` has no
/// `healthy` field, so the caller passes it.
pub fn live_read(snap: &Snapshot, healthy: bool) -> bool {
    healthy && !snap.parked
}

/// The ledger's request counts and lane give-ups in place of the status
/// read's, so each name shows one value.
///
/// Upstream: `ledgerCounts` (status_routes.zig:244).
pub fn ledger_counts(status: &mut tensorfold_engine::Status, snap: &Snapshot) {
    let Some(r) = &snap.requests else { return };
    status.running = r.running;
    status.waiting = r.waiting;
    status.preemptions = Some(r.requeued + r.yields);
}

/// The fallback body's counts, never a zero: none when the ledger is parked
/// or the parked stub (`stub`) answered.
///
/// Upstream: `parkedView` (status_routes.zig:254).
pub fn parked_view(snap: &Snapshot, status: &tensorfold_engine::Status, stub: bool) -> crate::metrics::Parked {
    let hide = snap.parked || stub;
    match &snap.requests {
        None => crate::metrics::Parked {
            parked: hide,
            running: status.running,
            waiting: status.waiting,
            generation: status.generation_tokens,
        },
        Some(r) => crate::metrics::Parked {
            parked: hide,
            running: r.running,
            waiting: r.waiting,
            generation: status.generation_tokens,
        },
    }
}

/// A histogram's median in ms: the bucket edge half the observations fall
/// under (+Inf is not reported).
///
/// Upstream: `medianMs` (status_routes.zig:307).
pub fn median_ms(h: &Histogram) -> Option<f64> {
    if h.n == 0 {
        return None;
    }
    let half = h.n.div_ceil(2);
    let mut seen: u64 = 0;
    for (i, &count) in h.counts.iter().enumerate() {
        seen += count;
        if seen >= half {
            return BUCKETS.get(i).map(|edge| edge * 1000.0);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use tensorfold_engine::SpeechInfo;

    /// Upstream: `status_routes.zig:324  test "model discovery reports fitted
    /// engine context equally for its served name and aliases"`.
    #[test]
    fn model_discovery_reports_fitted_engine_context_equally_for_name_and_aliases() {
        let info = Info {
            context_window: 8192,
            context_fitted: true,
            ..Info::default()
        };
        for id in ["served-model", "model-alias"] {
            let value = model_value(id, &info, 123, None, Inputs::default());
            assert_eq!(value["id"], id);
            assert_eq!(value["context_length"], 8192);
            assert_eq!(value["context_length"], value["max_model_len"]);
            assert_eq!(value["created"], 123);
        }
    }

    /// Upstream: `status_routes.zig:340  test "model discovery omits an
    /// unspecified context and preserves the full u32 limit"`.
    #[test]
    fn model_discovery_omits_unspecified_context_and_preserves_full_u32() {
        let unlimited = model_value("model", &Info::default(), 0, None, Inputs::default());
        assert!(unlimited.get("context_length").is_none());
        assert!(unlimited.get("max_model_len").is_none());
        let bounded = model_value(
            "model",
            &Info {
                context_window: u32::MAX,
                ..Info::default()
            },
            0,
            None,
            Inputs::default(),
        );
        assert_eq!(bounded["max_model_len"], u32::MAX);
    }

    /// Upstream: `status_routes.zig:352  test "model discovery distinguishes
    /// speech row and frame budgets from context"`.
    #[test]
    fn model_discovery_distinguishes_speech_row_and_frame_budgets_from_context() {
        let info = Info {
            context_window: 8192,
            speech: Some(SpeechInfo {
                max_prompt_tokens: 4095,
                max_frames: 4096,
                sample_rate: 44100,
                frame_length: 2048,
            }),
            ..Info::default()
        };
        for id in ["served", "alias"] {
            let value = model_value(id, &info, 0, None, Inputs::default());
            let speech = value.get("speech").unwrap();
            assert_eq!(speech["max_assembled_prompt_rows"], 4095);
            assert_eq!(speech["max_generated_acoustic_frames"], 4096);
            assert_eq!(speech["sample_rate_hz"], 44100);
            assert_eq!(speech["samples_per_acoustic_frame"], 2048);
            assert_eq!(speech["max_input_code_points"], 4096);
            assert_eq!(value["context_length"], 8192);
        }
        let text_only = model_value(
            "text",
            &Info {
                context_window: 8192,
                ..Info::default()
            },
            0,
            None,
            Inputs::default(),
        );
        assert!(text_only.get("speech").is_none());
    }

    /// Upstream: `status_routes.zig:376  test "model discovery adds reasoning
    /// to an entry only when the model has it"`.
    #[test]
    fn model_discovery_adds_reasoning_only_when_the_model_has_it() {
        let plain = model_value("model", &Info::default(), 0, None, Inputs::default());
        assert!(plain.get("reasoning").is_none());
        let r = reasoning_value(true, true, None, &["low".to_string()]);
        let thinking = model_value(
            "model",
            &Info {
                reasoning: true,
                ..Info::default()
            },
            0,
            Some(&r),
            Inputs::default(),
        );
        assert_eq!(thinking["reasoning"]["default_enabled"], true);
    }

    /// Upstream: `status_routes.zig:386  test "model discovery lists the
    /// template's levels, and none only behind a thinking switch"`.
    #[test]
    fn model_discovery_lists_levels_and_none_only_behind_thinking_switch() {
        let levels: Vec<String> = ["xhigh", "medium", "low"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let qwen = reasoning_value(true, true, None, &levels);
        let listed = qwen["supported_efforts"].as_array().unwrap();
        assert_eq!(listed.len(), 4);
        for (name, v) in ["xhigh", "medium", "low", "none"].iter().zip(listed) {
            assert_eq!(v, &json!(name));
        }
        let glm = reasoning_value(true, false, None, &levels);
        assert_eq!(glm["supported_efforts"].as_array().unwrap().len(), 3);
        let bare = reasoning_value(true, true, None, &[]);
        assert!(bare.get("supported_efforts").is_none());
    }

    /// Upstream: `status_routes.zig:403  test "model discovery names a default
    /// effort only when the server was started with one"`.
    #[test]
    fn model_discovery_names_default_effort_only_when_configured() {
        let levels: Vec<String> = ["xhigh", "medium", "low"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let plain = reasoning_value(true, true, None, &levels);
        assert!(plain.get("default_effort").is_none());
        assert_eq!(plain["default_enabled"], true);
        let started = reasoning_value(false, true, Some("low"), &levels);
        assert_eq!(started["default_effort"], "low");
        assert_eq!(started["default_enabled"], false);
    }

    /// Upstream: `status_routes.zig:419  test "model discovery respects the
    /// loaded engine's reasoning refusal despite template markers"`.
    #[test]
    fn model_discovery_respects_loaded_engine_reasoning_refusal() {
        let template = reasoning_value(
            true,
            true,
            Some("low"),
            &["low".to_string(), "high".to_string()],
        );
        for id in ["ocr", "scorer", "alias"] {
            let loaded = model_value(
                id,
                &Info {
                    reasoning: false,
                    ..Info::default()
                },
                0,
                Some(&template),
                Inputs::default(),
            );
            assert!(loaded.get("reasoning").is_none());
        }
        let text = model_value(
            "text",
            &Info {
                reasoning: true,
                ..Info::default()
            },
            0,
            Some(&template),
            Inputs::default(),
        );
        assert_eq!(text["reasoning"]["default_enabled"], true);
    }

    /// Upstream: `status_routes.zig:470  test "model discovery exposes engine
    /// capability booleans for every served name"`.
    #[test]
    fn model_discovery_exposes_engine_capability_booleans_for_every_name() {
        let info = Info {
            structures: true,
            greedy_only: true,
            logprobs: false,
            penalties: false,
            ..Info::default()
        };
        for id in ["primary", "alias"] {
            let entry = model_value(id, &info, 0, None, Inputs::default());
            let flags = entry.get("capabilities").unwrap();
            assert_eq!(flags["structures"], true);
            assert_eq!(flags["greedy_only"], true);
            assert_eq!(flags["logprobs"], false);
            assert_eq!(flags["penalties"], false);
            assert_eq!(flags["vision"], false);
        }
    }

    /// Upstream: `status_routes.zig:531  test "model discovery publishes the
    /// thinking facts last in its one capabilities object, after the engine's
    /// flags"`.
    #[test]
    fn model_discovery_publishes_capabilities_in_declaration_order() {
        let entry_keys = [
            "id",
            "object",
            "created",
            "owned_by",
            "capabilities",
            "context_length",
            "max_model_len",
            "input_types",
        ];
        for (switch, applicable) in [(false, false), (true, false), (false, true), (true, true)] {
            let info = Info {
                context_window: 8,
                thinking_switch: switch,
                thinking_applicable: applicable,
                ..Info::default()
            };
            let entry = model_value("model", &info, 0, None, Inputs::default());
            let keys: Vec<&String> = entry.as_object().unwrap().keys().collect();
            assert_eq!(keys.len(), entry_keys.len());
            for (want, got) in entry_keys.iter().zip(&keys) {
                assert_eq!(want, got);
            }
            let flags = entry["capabilities"].as_object().unwrap();
            let names: Vec<&str> = Capability::ALL.iter().map(|&c| capability_name(c)).collect();
            assert_eq!(flags.len(), names.len());
            for (want, got) in names.iter().zip(flags.keys()) {
                assert_eq!(want, got);
            }
            let n = names.len();
            assert_eq!(flags.keys().nth(n - 3).map(String::as_str), Some("rerank"));
            assert_eq!(flags.keys().nth(n - 2).map(String::as_str), Some("thinking_switch"));
            assert_eq!(flags.keys().nth(n - 1).map(String::as_str), Some("thinking_applicable"));
            assert_eq!(
                flags["thinking_switch"],
                info.capability(Capability::ThinkingSwitch)
            );
            assert_eq!(
                flags["thinking_applicable"],
                info.capability(Capability::ThinkingApplicable)
            );
        }
    }

    /// Upstream: `status_routes.zig:224  test "the scrape reads an engine live
    /// only when it is healthy and the ledger snapshot is not parked"`.
    #[test]
    fn the_scrape_reads_an_engine_live_only_when_healthy_and_not_parked() {
        let mut snap = Snapshot {
            instance: [b'a'; 32],
            start_s: 0,
            parked: false,
            lanes: 1,
            http: [0; crate::load_ledger::GROUPS],
            refusals: [0; crate::load_ledger::reasons::REFUSALS],
            failures: [0; crate::load_ledger::reasons::FAILURES],
            requests: None,
            work: None,
            capacity: None,
            pool: None,
        };
        assert!(live_read(&snap, true));
        assert!(!live_read(&snap, false));
        snap.parked = true;
        assert!(!live_read(&snap, true));
    }

    /// Upstream: `status_routes.zig:271  test "the fallback body hides engine
    /// counts the parked stub answered, also while the ledger is not yet
    /// parked"`.
    #[test]
    fn the_fallback_body_hides_counts_the_parked_stub_answered() {
        let snap = Snapshot {
            instance: [b'a'; 32],
            start_s: 0,
            parked: false,
            lanes: 1,
            http: [0; crate::load_ledger::GROUPS],
            refusals: [0; crate::load_ledger::reasons::REFUSALS],
            failures: [0; crate::load_ledger::reasons::FAILURES],
            requests: None,
            work: None,
            capacity: None,
            pool: None,
        };
        assert!(parked_view(&snap, &tensorfold_engine::Status::default(), true).parked);
        let status = tensorfold_engine::Status {
            running: 2,
            ..Default::default()
        };
        assert!(!parked_view(&snap, &status, false).parked);
    }

    /// Upstream: `status_routes.zig:244  test "ledgerCounts"` — port-added
    /// checks for the ledger swap and median bucket edge.
    #[test]
    fn ledger_counts_replace_status_and_median_is_a_bucket_edge() {
        let snap = Snapshot {
            instance: [0; 32],
            start_s: 0,
            parked: false,
            lanes: 1,
            http: [0; crate::load_ledger::GROUPS],
            refusals: [0; crate::load_ledger::reasons::REFUSALS],
            failures: [0; crate::load_ledger::reasons::FAILURES],
            requests: Some(crate::load_ledger::Requests {
                running: 3,
                waiting: 4,
                requeued: 2,
                yields: 5,
                ..Default::default()
            }),
            work: None,
            capacity: None,
            pool: None,
        };
        let mut status = tensorfold_engine::Status::default();
        ledger_counts(&mut status, &snap);
        assert_eq!(status.running, 3);
        assert_eq!(status.waiting, 4);
        assert_eq!(status.preemptions, Some(7));
        let mut h = Histogram::new(&BUCKETS);
        assert_eq!(median_ms(&h), None);
        h.observe(0.05);
        h.observe(5.0);
        assert_eq!(median_ms(&h), Some(50.0));
    }
}
