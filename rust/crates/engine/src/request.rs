//! What a request to the engine carries.
//!
//! Port of the `Request`-side declarations of `zig/src/core/engine_api.zig`
//! (`Stop`, `CallGate`, `Structure`, `Request`).

use crate::engine::Feature;
use crate::sampling::{Penalties, Sampling};
use crate::stream::{Audio, Image};
use std::sync::Arc;
use std::sync::atomic::AtomicU32;

/// The request's stop strings, checked on the engine's thread after each committed token
/// (the server decodes the tail).
///
/// Upstream: `engine_api.zig:19  pub const Stop = struct { ctx, check }` — a ctx + function
/// pointer pair, ported here as an owned box: the request owns its check for as
/// long as it lives (upstream keeps the caller's ctx alive the same way). The
/// callback must not re-enter the engine.
pub trait StopCheck: Send {
    /// `emitted` is every token committed so far, in order; true ends the reply.
    fn should_stop(&mut self, emitted: &[u32]) -> bool;
}

/// A codec failure for [`CopyCodec`].
pub type CodecError = Box<dyn std::error::Error + Send + Sync>;

/// Optional text codec for shadow suffix copies (`Request.copy_codec`).
///
/// Upstream: `lanes/proposer.zig:7  pub const TextCodec`, re-exported at
/// `engine_api.zig:46` as `CopyCodec`. The lanes crate keeps the raw
/// `{ctx, decode, encode, piece}` record for its proposer; the engine crate
/// expresses the same contract as an object-safe trait below the lanes crate.
/// `decode` turns token ids to text, `encode` turns text to token ids, and
/// `piece` gives one token's bytes when the codec has a table.
pub trait CopyCodec: Send {
    /// Decode `ids` to text.
    ///
    /// # Errors
    /// The codec's own refusal.
    fn decode(&self, ids: &[u32]) -> Result<Vec<u8>, CodecError>;
    /// Encode `text` to token ids.
    ///
    /// # Errors
    /// The codec's own refusal.
    fn encode(&self, text: &[u8]) -> Result<Vec<u32>, CodecError>;
    /// One token's bytes, when the codec can give them.
    fn piece(&self, _id: u32) -> Option<&[u8]> {
        None
    }
}

/// tool_choice "required" or a named function: outside a think block the answer opens a
/// call to an offered tool.
///
/// Upstream: `engine_api.zig:25  pub const CallGate = struct { ... }`.
#[derive(Clone, Copy, Debug, Default)]
pub struct CallGate<'a> {
    /// The token that opens a call, the template text before the name, and the mark that
    /// ends the name.
    pub opener: u32,
    pub lead: &'a str,
    pub tail: &'a str,
    /// Offered names (empty: any); the gate completes a name its prefix starts.
    pub names: &'a [&'a str],
    pub think_open: Option<u32>,
    pub think_end: Option<u32>,
}

/// response_format and the guided_* fields: every token keeps the reply inside this grammar.
///
/// Upstream: `engine_api.zig:36  pub const Structure = struct { kind, text, after }`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StructureKind {
    Json,
    JsonSchema,
    Regex,
    Choice,
    Grammar,
    StructuralTag,
}

impl StructureKind {
    /// The tag name, as Zig's `@tagName` prints it.
    pub fn name(self) -> &'static str {
        match self {
            StructureKind::Json => "json",
            StructureKind::JsonSchema => "json_schema",
            StructureKind::Regex => "regex",
            StructureKind::Choice => "choice",
            StructureKind::Grammar => "grammar",
            StructureKind::StructuralTag => "structural_tag",
        }
    }
}

/// response_format and the guided_* fields: every token keeps the reply inside
/// this grammar.
///
/// Upstream: `engine_request_controls.zig:13  pub const Structure`. The Zig
/// `compiler`/`compiled` grammar handles live in the lanes crate; here they are
/// opaque [`Feature`] payloads (a compiled grammar is an owned payload whose
/// drop releases it), keeping the engine crate dependency-free.
#[derive(Clone, Debug)]
pub struct Structure<'a> {
    pub kind: StructureKind,
    /// The name a refusal gives it: a body field, tool_choice, or a route's
    /// own (text.format, output_config.format).
    pub field: &'a str,
    /// The schema (JSON text), regex, choices (a JSON array), EBNF or
    /// structural tag; empty for any JSON object.
    pub text: &'a str,
    /// With thinking on, the grammar starts after this token.
    pub after: Option<u32>,
    /// The server's compiler, which has compiled `text` once already (the
    /// engine's compile is then a cache hit).
    pub compiler: Option<Feature>,
    /// That compile, which the engine reads instead of compiling again; the
    /// server frees it after `finished`.
    pub compiled: Option<Feature>,
    /// grammar_budget: mask tokens after which the reply could no longer
    /// complete within its token limits.
    pub budget: bool,
}

impl Default for Structure<'_> {
    fn default() -> Structure<'static> {
        Structure {
            kind: StructureKind::Json,
            field: "response_format",
            text: "",
            after: None,
            compiler: None,
            compiled: None,
            budget: false,
        }
    }
}

impl Structure<'_> {
    /// Release the compiled grammar handle; with owned `Feature` payloads this
    /// is dropping it, matching upstream's explicit `free`.
    pub fn free(&mut self) {
        self.compiled = None;
    }
}

/// Decoded intervals [start, end), sorted, nonempty and strictly separated.
///
/// Upstream encodes these as `[2]u32` pairs; `engine.rs` validates them exactly like
/// `zig/src/core/cache_modes.zig` does when a real engine arrives (Phase 1).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Span {
    pub start: u32,
    pub end: u32,
}

/// A reply to decode.
///
/// Upstream: `engine_api.zig:46  pub const Request = struct { ... }`. The upstream comment
/// on the contract: "The request and every slice in it stay valid until its `finished`
/// event." In Rust the borrows in `Request<'a>` tie the request to the caller's scope;
/// an engine may not hold any of them beyond `Engine::submit` — it must copy what it
/// keeps, which is what the Zig engines do with their `Open`-time allocations.
///
/// No `Clone`/`Copy`: the `stop` field carries a unique callback borrower, exactly one
/// a request, the way the Zig ctx pointer is.
pub struct Request<'a> {
    /// Accounts for an external request when usage collection is enabled.
    /// Upstream: `usage: ?lanes.pocket_usage.Observer`; carried as an opaque
    /// [`Feature`] seam for the lanes observer payload.
    pub usage: Option<Feature>,
    pub prompt: &'a [u32],
    /// The embedding batch, when the engine serves embeddings (upstream
    /// `embedding: ?lanes.embedding.Batch`). Wrapped as an opaque [`Feature`]
    /// so the engine crate stays dependency-free.
    pub embedding: Option<Feature>,
    /// A readout spec, when the engine answers readout requests (upstream
    /// `readout: ?*const lanes.readout.Spec`), wrapped as a [`Feature`].
    pub readout: Option<Feature>,
    pub max_tokens: u32,
    pub sampling: Option<Sampling>,
    /// presence_penalty and frequency_penalty, applied where `Info.penalties`.
    pub penalties: Penalties,
    /// Tokens that end the reply as `stop` (the token is delivered); empty when the
    /// request ignores EOS.
    pub eos: &'a [u32],
    pub stop: Option<Box<dyn StopCheck + 'a>>,
    /// Optional text codec for shadow suffix copies (None: raw token suffix lookup only).
    pub copy_codec: Option<Box<dyn CopyCodec + 'a>>,
    /// false: one token a round and no drafts, the serial reference drafted replies must
    /// equal.
    pub drafts: bool,
    /// Background work yields to foreground arrivals.
    pub background: bool,
    /// The prompt length its kept states count as (0: its own); a pass
    /// prefilling a reply carries that request's.
    pub born: u32,
    /// Prompt prefix lengths worth keeping for a later turn: the rendered history, then
    /// shared system blocks.
    pub history_len: u32,
    pub shared_prefixes: &'a [u32],
    /// Where the latest user message's text starts: a state kept before it lets an edit of
    /// that turn resume (0: none).
    pub rewind_len: u32,
    /// End of the latest user message in this prompt (0: unknown); background
    /// reply passes leave it unknown.
    pub user_end: u32,
    /// Where the prompt's prefill chunks start after 0 (Python's PrefillPlan at
    /// `Info.prefill_step`); empty: the engine's own.
    pub chunks: &'a [u32],
    /// Where each message the chat template renders begins, sorted, past 0;
    /// empty for raw prompts (never a cut).
    pub message_starts: &'a [u32],
    /// Decoded intervals [start,end), sorted, nonempty and strictly separated; an empty
    /// list uses prompt arithmetic.
    pub decode_spans: &'a [Span],
    /// Most reply tokens inside a think block before the engine writes `think_close`
    /// (0: no limit).
    pub think_budget: u32,
    pub think_close: &'a [u32],
    pub think_end: Option<u32>,
    /// Reply tokens after `think_end` at most, within `max_tokens` (0:
    /// `max_tokens` alone; `Info.answer_limit`).
    pub answer_max: u32,
    /// The offered tools as JSON text, for drafters that propose a call's structure;
    /// empty: no tools.
    pub tools_json: &'a str,
    /// Set only when `Info` says the engine enforces it.
    pub call: Option<CallGate<'a>>,
    pub structure: Option<Structure<'a>>,
    /// Stop a short exact cycle while the think block is open.
    pub loop_guard: bool,
    /// With `loop_guard`: the reply ends where the guard fires, with no forced
    /// close and no answer after it.
    pub loop_stop: bool,
    /// The prompt row (the assistant header's last) where routed lessons
    /// decide whether they act (None: none acts).
    pub decide: Option<u32>,
    /// Logprob rows for each reply token with this many best tokens (0..20), when
    /// `Info.logprobs`; None: none.
    pub logprobs: Option<u8>,
    /// Rows for each prompt token after the first, with ranks and this many
    /// best tokens, when `Info.prompt_logprobs`.
    pub prompt_logprobs: Option<u8>,
    /// Images whose rows replace placeholder tokens of `prompt`, in order;
    /// only when `Info.vision` is set.
    pub images: &'a [Image<'a>],
    /// Audio clips whose rows replace placeholder tokens of `prompt`, in
    /// order; only when `Info.audio` is set.
    pub audios: &'a [Audio<'a>],
    /// Send a progress event after each prompt call that leaves the pass open
    /// (engine_api's `return_progress`).
    pub return_progress: bool,
    /// The model as shipped: no learned neuron acts on its rows, no prompt
    /// state is kept or reused (a lesson's writer).
    pub untaught: bool,
    /// A streamed reply's tokens its client has not read yet (the server's
    /// mailbox counts them); None: not watched.
    ///
    /// Upstream: `engine_request.zig:81  unread: ?*const std.atomic.Value(u32)`.
    /// The port owns the counter here so the request and the client share it
    /// safely across the submit boundary.
    pub unread: Option<Arc<AtomicU32>>,
    /// The prompt as the prompt cache matches it (each image's placeholders by its content); empty: `prompt`.
    pub cache_key: &'a [u32],
    /// `cache_key` is salted (`cache_salt`): the lane host neither drafts from
    /// nor adds to Recall's shared record.
    pub salted: bool,
    /// The full salt id that produced `cache_key`, compared separately from its
    /// non-injective masked words.
    pub cache_salt: u64,
    /// A handover scope's private prompt store (0: the shared cache). Never
    /// falls back to the shared one.
    pub scope: u64,
    /// Folded Memory Weights v3: latest user-turn token ids for the neural
    /// gate (empty: skip memory gating).
    pub memory_query: &'a [u32],
    /// Leading prompt tokens to strip when memory fires (e.g. an empty
    /// template system header).
    pub memory_strip: u32,
}

impl<'a> Request<'a> {
    /// The cache-tenant identity: None for an unsalted request, the exact
    /// numeric salt otherwise. Upstream: `Request.cacheSalt` (engine_request.zig:132).
    pub fn cache_salt(&self) -> Option<u64> {
        if self.salted { Some(self.cache_salt) } else { None }
    }

    /// The prompt as the prompt cache matches it: an image request's placeholders
    /// stand for their images. Upstream: `Request.cacheKey` (engine_request.zig:137).
    pub fn cache_key(&self) -> &'a [u32] {
        if self.cache_key.is_empty() {
            self.prompt
        } else {
            self.cache_key
        }
    }

    /// No token is drawn: the backend answers from the prompt's rows (an
    /// embedding or a readout).
    /// Upstream: `engine_request.zig:106  pub fn promptOnly`.
    pub fn prompt_only(&self) -> bool {
        self.embedding.is_some() || self.readout.is_some()
    }

    /// The prompt length its kept states count as: its own, or for a warm pass
    /// the request whose reply it prefills.
    /// Upstream: `engine_request.zig:111  pub fn bornLen`.
    pub fn born_len(&self) -> u32 {
        if self.born > 0 {
            self.born
        } else {
            u32::try_from(self.prompt.len()).unwrap_or(u32::MAX)
        }
    }

    /// True for a post-reply background warm pass whose kept states belong to
    /// the preceding reply's turn.
    /// Upstream: `engine_request.zig:116  pub fn isWarmContinuation`.
    pub fn is_warm_continuation(&self) -> bool {
        self.background
            && self.max_tokens == 0
            && self.born > 0
            && (self.born as usize) < self.prompt.len()
    }
}

impl<'a> Default for Request<'a> {
    /// Mirrors the Zig struct's field defaults (`= true`, `= 0`, `= &.{}` etc.).
    fn default() -> Self {
        Request {
            usage: None,
            prompt: &[],
            embedding: None,
            readout: None,
            max_tokens: 0,
            sampling: None,
            penalties: Penalties::default(),
            eos: &[],
            stop: None,
            copy_codec: None,
            drafts: true,
            background: false,
            born: 0,
            history_len: 0,
            shared_prefixes: &[],
            rewind_len: 0,
            user_end: 0,
            chunks: &[],
            message_starts: &[],
            decode_spans: &[],
            think_budget: 0,
            think_close: &[],
            think_end: None,
            answer_max: 0,
            tools_json: "",
            call: None,
            structure: None,
            loop_guard: false,
            loop_stop: false,
            decide: None,
            logprobs: None,
            prompt_logprobs: None,
            images: &[],
            audios: &[],
            return_progress: false,
            untaught: false,
            unread: None,
            cache_key: &[],
            salted: false,
            cache_salt: 0,
            scope: 0,
            memory_query: &[],
            memory_strip: 0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The request's new fields default off: no lesson writer, no salt, the
    /// shared store.
    #[test]
    fn the_request_defaults_are_off() {
        let r = Request::default();
        assert!(!r.untaught && !r.salted);
        assert_eq!(r.scope, 0);
        assert!(r.unread.is_none());
        assert!(r.embedding.is_none() && r.readout.is_none());
        assert_eq!(r.born, 0);
        assert_eq!(r.answer_max, 0);
        assert!(!r.loop_stop && r.decide.is_none());
        assert!(r.prompt_logprobs.is_none());
        assert!(r.message_starts.is_empty() && r.memory_query.is_empty());
        assert_eq!((r.user_end, r.memory_strip), (0, 0));
        assert!(r.usage.is_none() && r.copy_codec.is_none());
        assert!(!r.penalties.active());
        assert!(r.images.is_empty() && r.audios.is_empty());
    }

    /// Port-added: the request's new fields carry penalties, images, audio
    /// and the copy codec through the contract.
    #[test]
    fn request_media_penalties_and_codec_fields_round_trip() {
        struct Codec;
        impl CopyCodec for Codec {
            fn decode(&self, ids: &[u32]) -> Result<Vec<u8>, CodecError> {
                Ok(ids.iter().map(|id| *id as u8).collect())
            }
            fn encode(&self, text: &[u8]) -> Result<Vec<u32>, CodecError> {
                Ok(text.iter().map(|b| u32::from(*b)).collect())
            }
            fn piece(&self, id: u32) -> Option<&[u8]> {
                (id == 65).then_some(b"A")
            }
        }
        let pixels = [0.25f32, -0.5];
        let images = [Image {
            pixels: &pixels,
            gh: 1,
            gw: 2,
            at: 3,
            tokens: 2,
            content_size: Some([2, 1]),
            hash: 9,
        }];
        let audios = [Audio {
            samples: &pixels,
            at: 5,
            tokens: 2,
            hash: 11,
        }];
        let r = Request {
            penalties: Penalties {
                presence: 0.5,
                frequency: 0.25,
            },
            images: &images,
            audios: &audios,
            copy_codec: Some(Box::new(Codec)),
            usage: Some(Feature::new(7u8)),
            ..Request::default()
        };
        assert!(r.penalties.active());
        assert_eq!(r.penalties.of(4), 1.5);
        assert_eq!(r.images.len(), 1);
        assert_eq!(r.images[0].content_size, Some([2, 1]));
        assert_eq!(r.audios[0].hash, 11);
        assert_eq!(r.usage.as_ref().unwrap().downcast_ref::<u8>(), Some(&7));
        let codec = r.copy_codec.as_deref().unwrap();
        assert_eq!(codec.decode(&[1, 2]).unwrap(), vec![1, 2]);
        assert_eq!(codec.encode(b"AB").unwrap(), vec![65, 66]);
        assert_eq!(codec.piece(65), Some(&b"A"[..]));
        assert_eq!(codec.piece(66), None);
    }

    #[test]
    fn request_helpers_match_upstream_semantics() {
        let prompt = [1u32, 2, 3, 4, 5];
        let key = [9u32, 8];
        let mut r = Request {
            prompt: &prompt,
            cache_key: &key,
            ..Request::default()
        };
        // cache key falls back to prompt and salt only when salted.
        assert_eq!(r.cache_key(), key.as_slice());
        r.cache_key = &[];
        assert_eq!(r.cache_key(), prompt.as_slice());
        assert_eq!(r.cache_salt(), None);
        r.salted = true;
        r.cache_salt = 0x5a17;
        assert_eq!(r.cache_salt(), Some(0x5a17));

        // prompt_only: embedding or readout present.
        assert!(!r.prompt_only());
        r.embedding = Some(Feature::new(()));
        assert!(r.prompt_only());
        r.embedding = None;
        r.readout = Some(Feature::new(()));
        assert!(r.prompt_only());
        assert!(!Request::default().prompt_only());

        // born_len: own prompt length unless born is set.
        assert_eq!(r.born_len(), 5);
        r.born = 3;
        assert_eq!(r.born_len(), 3);

        // warm continuation: background, no tokens, born inside the prompt.
        r.background = true;
        assert_eq!(r.max_tokens, 0);
        assert!(r.is_warm_continuation());
        let cases = [
            (false, 0, 3, 5, false),
            (true, 1, 3, 5, false),
            (true, 0, 0, 5, false),
            (true, 0, 5, 5, false),
            (true, 0, 6, 5, false),
            (true, 0, 4, 5, true),
        ];
        for (background, max_tokens, born, plen, want) in cases {
            let p = vec![0u32; plen];
            let r = Request {
                prompt: &p,
                background,
                max_tokens,
                born,
                ..Request::default()
            };
            assert_eq!(r.is_warm_continuation(), want, "{background} {max_tokens} {born} {plen}");
        }
    }

    #[test]
    fn call_gate_and_structure_defaults_and_kinds() {
        let g = CallGate::default();
        assert_eq!(g.opener, 0);
        assert_eq!((g.lead, g.tail), ("", ""));
        assert!(g.names.is_empty());
        assert_eq!((g.think_open, g.think_end), (None, None));
        let s = Structure::default();
        assert_eq!(s.kind, StructureKind::Json);
        assert_eq!(s.field, "response_format");
        assert!(!s.budget);
        assert!(s.compiler.is_none() && s.compiled.is_none());
        let kinds = [
            (StructureKind::Json, "json"),
            (StructureKind::JsonSchema, "json_schema"),
            (StructureKind::Regex, "regex"),
            (StructureKind::Choice, "choice"),
            (StructureKind::Grammar, "grammar"),
            (StructureKind::StructuralTag, "structural_tag"),
        ];
        for (k, n) in kinds {
            assert_eq!(k.name(), n);
        }
        let mut owned = Structure {
            compiled: Some(Feature::new(7u8)),
            ..Structure::default()
        };
        owned.free();
        assert!(owned.compiled.is_none());
    }
}
