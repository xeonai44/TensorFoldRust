//! serve --check-request FILE: whether a request body would be refused, in the
//! words a live request gets, unsent.
//!
//! Port of `zig/src/server/request_check.zig` (98 lines): the `Verdict` union
//! (lines 11-17), the host-safe dry run `check` over the ported route
//! `openai.plan`/`chat.prepare` stages (lines 20-57), the file driver `run`
//! (lines 60-78) and the report `write` (lines 86-98). No socket, engine
//! submission or request-log write happens.

use crate::errors::{self, Kind, Refused};
use crate::openai_prepare;
use crate::state::AppState;
use serde_json::Value;
use std::io::{Read, Write};

/// A request the dry run does not fully check.
pub const UNCHECKED_PROMPT_LIST: &str =
    "a list of prompts: each is rendered and checked only when served";
/// --cortheon rewrites chat requests before the checks.
pub const UNCHECKED_CORTHEON: &str =
    "--cortheon: its program rewrites the request before the checks";

/// The largest request body `--check-request` reads (upstream's `.limited(64 << 20)`).
pub const READ_LIMIT: u64 = 64 << 20;

/// The verdict on `raw` as POST /v1/chat/completions (`is_chat`) or
/// /v1/completions gives it.
///
/// Upstream: `Verdict` (request_check.zig:11).
#[derive(Clone, Debug, PartialEq)]
pub enum Verdict {
    Admitted {
        prompt_tokens: usize,
        max_tokens: u32,
        may_compact: bool,
    },
    /// The status and body a live request gets; a stream sends a context
    /// refusal as its error event after a 200.
    Refused {
        status: u16,
        body: Value,
        streamed: bool,
    },
    /// Over the window under --compact-at: the server would compact the
    /// conversation, which generates.
    Compacts,
    /// A part of the run this dry run does not take, named.
    Unchecked(String),
}

/// The route line's spelling for the request kind.
fn route(is_chat: bool) -> &'static str {
    if is_chat {
        "/v1/chat/completions"
    } else {
        "/v1/completions"
    }
}

/// A planning-stage refusal in the shape `request_check.zig:21-24` returns:
/// `cx.status()` with `openai.wrapError(openai.errorBody(cx, field))`,
/// never a streamed error event.
fn plan_refusal(refused: &Refused, field: &str) -> Verdict {
    Verdict::Refused {
        status: refused.status(),
        body: errors::wrap_error(errors::error_body(refused, field)),
        streamed: false,
    }
}

/// The `openai.plan` head checks the port keeps outside `chat.prepare`:
/// object and numeric coercion, modalities, choice count, a completion prompt
/// list (only when no non-empty messages came) and `n > 1` with a prompt
/// list. Ordered as upstream `openai.zig:121-148`.
struct PlanHead {
    body: Value,
    streamed: bool,
    n: u32,
    prompts: Vec<String>,
}

fn plan_preflight(is_chat: bool, raw: &Value) -> Result<PlanHead, Verdict> {
    let field = if is_chat { "messages" } else { "prompt" };
    crate::fields::require_object(raw).map_err(|r| plan_refusal(&r, field))?;
    let body = match crate::fields::parse_numbers(raw) {
        Ok(body) => body,
        Err(message) => return Err(plan_refusal(&Refused::request(message), field)),
    };
    if let Err(message) = crate::fields::validate_modalities(&body) {
        return Err(plan_refusal(&Refused::request(message), field));
    }
    let n = match crate::fields::choice_count(&body) {
        Ok(n) => n,
        Err(message) => return Err(plan_refusal(&Refused::request(message), field)),
    };
    let has_messages = body
        .get("messages")
        .and_then(Value::as_array)
        .is_some_and(|list| !list.is_empty());
    let prompts = if is_chat || has_messages {
        Vec::new()
    } else {
        match crate::prompt_list::texts(body.get("prompt")) {
            Ok(prompts) => prompts,
            Err(refused) => return Err(plan_refusal(&refused, field)),
        }
    };
    if n > 1 && !prompts.is_empty() {
        return Err(plan_refusal(
            &Refused::request("n above 1 cannot be served with a list of prompts"),
            field,
        ));
    }
    let streamed = body.get("stream").is_some_and(crate::pyrepr::truthy);
    Ok(PlanHead {
        body,
        streamed,
        n,
        prompts,
    })
}

/// The late `openai.plan` checks that are pure host and mirror
/// `openai.zig:170-183`: streamed `return_progress` over `n > 1` or a prompt
/// list, a non-boolean `parallel_tool_calls` and token streams. Upstream runs
/// these after the prepare-plan fields; the port keeps them here so both the
/// admitted path and the unchecked prompt-list/Cortheon paths see them.
fn plan_tail(state: &AppState, is_chat: bool, head: &PlanHead) -> Result<(), Verdict> {
    let field = if is_chat { "messages" } else { "prompt" };
    if head.streamed
        && head
            .body
            .get("return_progress")
            .is_some_and(crate::pyrepr::truthy)
        && (head.n > 1 || !head.prompts.is_empty())
    {
        return Err(plan_refusal(
            &Refused::request(
                "return_progress cannot be served with n above 1 or a list of prompts",
            ),
            field,
        ));
    }
    if let Some(p) = head.body.get("parallel_tool_calls") {
        if p.as_bool().is_none() {
            return Err(plan_refusal(
                &Refused::request("parallel_tool_calls must be a boolean"),
                field,
            ));
        }
    }
    if let Err(refused) =
        crate::token_stream::requested(&head.body, head.streamed, state.config.cortheon && is_chat)
    {
        return Err(plan_refusal(&refused, field));
    }
    Ok(())
}

/// The rest of `openai.plan`'s pure-host checks for the verdicts that do not
/// run `chat.prepare` (`request_check.zig:30-33` still runs the whole plan
/// before it reports a prompt list or Cortheon unchecked): grammar refusal,
/// thinking fields, legacy/completion logprobs for `kept_probs`,
/// `kept_probs`, `completion_echo.plan` and `cache_salt.field`.
fn plan_unchecked_tail(state: &AppState, is_chat: bool, head: &PlanHead) -> Result<(), Verdict> {
    let field = if is_chat { "messages" } else { "prompt" };
    let body = &head.body;
    if let Err(message) = crate::grammar::refusal(body) {
        return Err(plan_refusal(&Refused::request(message), field));
    }
    let levels: Vec<&str> = state
        .text
        .as_ref()
        .map(|t| t.effort_levels.iter().map(String::as_str).collect())
        .unwrap_or_default();
    if let Err(message) = crate::fields::thinking_fields(body, &levels) {
        return Err(plan_refusal(&Refused::request(message), field));
    }
    let exact_bytes = body.get("logprobs").is_some_and(crate::pyrepr::truthy)
        && state.engine_info.as_ref().is_some_and(|i| i.logprobs)
        && state
            .text
            .as_ref()
            .is_some_and(|t| t.tokenizer.token_bytes(0).is_some());
    let logprobs = if is_chat {
        crate::fields::probability_options(body, exact_bytes)
    } else {
        crate::fields::completion_logprobs(body, exact_bytes)
    };
    let logprobs = match logprobs {
        Ok(count) => count,
        Err(message) => return Err(plan_refusal(&Refused::request(message), field)),
    };
    if let Err(refused) = crate::cache_salt::field(&state.tool_ids, body) {
        return Err(plan_refusal(&refused, field));
    }
    if let Err(refused) = crate::kept_probs::asked(body, logprobs) {
        return Err(plan_refusal(&refused, field));
    }
    let prompt_rows = state
        .engine_info
        .as_ref()
        .is_some_and(|i| i.prompt_logprobs);
    if let Err(message) = crate::completion_echo::plan(body, !is_chat, head.streamed, prompt_rows) {
        return Err(plan_refusal(&Refused::request(message), field));
    }
    plan_tail(state, is_chat, head)
}

/// The verdict on `raw` as POST /v1/chat/completions (`is_chat`) or
/// /v1/completions gives it, the engine never asked.
///
/// Upstream: `check` (request_check.zig:20).
#[must_use]
pub fn check(state: &AppState, is_chat: bool, raw: &Value) -> Verdict {
    let field = if is_chat { "messages" } else { "prompt" };
    let head = match plan_preflight(is_chat, raw) {
        Ok(head) => head,
        Err(verdict) => return verdict,
    };
    let unchecked_list = !head.prompts.is_empty();
    let unchecked_cortheon = state.cortheon.is_some() && is_chat;
    if unchecked_list || unchecked_cortheon {
        // Upstream `request_check.zig:30` calls the whole `openai.plan` before
        // the prompt-list or Cortheon unchecked verdicts; validate the rest of
        // the plan's pure-host checks before reporting them unchecked.
        if let Err(verdict) = plan_unchecked_tail(state, is_chat, &head) {
            return verdict;
        }
        if unchecked_list {
            return Verdict::Unchecked(UNCHECKED_PROMPT_LIST.to_string());
        }
        return Verdict::Unchecked(UNCHECKED_CORTHEON.to_string());
    }
    let prepared = if is_chat {
        crate::chat::prepare_for_check(state, raw)
    } else {
        crate::chat::prepare_completion_for_check(state, raw)
    };
    match prepared {
        Ok(prepared) => {
            if let Err(verdict) = plan_tail(state, is_chat, &head) {
                return verdict;
            }
            Verdict::Admitted {
                prompt_tokens: prepared.prompt_len,
                max_tokens: prepared.request.max_tokens,
                may_compact: state.config.compact_at.is_some(),
            }
        }
        Err(mut refused) => {
            let context = refused.kind == Kind::ContextLength;
            if context
                && state.config.compact_at.is_some()
                && state
                    .engine_info
                    .as_ref()
                    .is_some_and(|info| info.context_window > 0)
            {
                return Verdict::Compacts;
            }
            if refused.kind == Kind::Other {
                refused.kind = Kind::Server;
            }
            let streamed_error = context && head.streamed;
            let status = if streamed_error {
                200
            } else {
                openai_prepare::fail_status(&refused)
            };
            Verdict::Refused {
                status,
                body: errors::wrap_error(errors::error_body(&refused, field)),
                streamed: streamed_error,
            }
        }
    }
}

/// The dry run's report: its first line the verdict, a refusal's body after it
/// exactly as the server sends it.
///
/// Upstream: `write` (request_check.zig:87). The Zig writer becomes an owned
/// `String`; the body uses serde_json's compact text (non-ASCII kept, as
/// `json.stringify(.{ .ascii = false })` does).
#[must_use]
pub fn write(path: &str, is_chat: bool, verdict: &Verdict) -> String {
    let route = route(is_chat);
    match verdict {
        Verdict::Admitted {
            prompt_tokens,
            max_tokens,
            may_compact,
        } => format!(
            "{path} as {route}: admitted ({prompt_tokens} prompt tokens, a reply of at most {max_tokens}{}); nothing generated\n",
            if *may_compact {
                "; --compact-at may compact it first"
            } else {
                ""
            }
        ),
        Verdict::Refused {
            status,
            body,
            streamed,
        } => {
            let mut out = if *streamed {
                format!("{path} as {route}: refused, as a stream's error event\n")
            } else {
                format!("{path} as {route}: refused, HTTP {status}\n")
            };
            let encoded = serde_json::to_string(body).unwrap_or_else(|_| "null".to_string());
            out.push_str(&encoded);
            out.push('\n');
            out
        }
        Verdict::Compacts => format!(
            "{path} as {route}: over the context window; --compact-at would compact it (not run here)\n"
        ),
        Verdict::Unchecked(why) => {
            format!("{path} as {route}: not checked: {why}\n")
        }
    }
}

/// The Zig error name for a file-read failure (labelled adaptation: Rust's
/// `io::ErrorKind` mapped to the names `std.Io.Dir.readFileAlloc` reports).
fn zig_read_error_name(error: &std::io::Error) -> &'static str {
    match error.kind() {
        std::io::ErrorKind::NotFound => "FileNotFound",
        std::io::ErrorKind::PermissionDenied => "AccessDenied",
        std::io::ErrorKind::IsADirectory => "IsDir",
        std::io::ErrorKind::InvalidData => "InvalidData",
        _ => "Unexpected",
    }
}

/// Read and check `path`, writing the report or error to the given streams:
/// 0 admitted, 1 not.
///
/// Upstream: `run` (request_check.zig:60) — `out` is stdout and `err` is
/// stderr; the bounded read, JSON refusal and route choice mirror it.
pub fn run_to(state: &AppState, path: &str, out: &mut dyn Write, err: &mut dyn Write) -> u8 {
    let file = match std::fs::File::open(path) {
        Ok(file) => file,
        Err(error) => {
            let _ = writeln!(
                err,
                "tensorfold: --check-request: cannot read {path} ({})",
                zig_read_error_name(&error)
            );
            return 1;
        }
    };
    let mut bytes = Vec::new();
    if let Err(error) = file.take(READ_LIMIT + 1).read_to_end(&mut bytes) {
        let _ = writeln!(
            err,
            "tensorfold: --check-request: cannot read {path} ({})",
            zig_read_error_name(&error)
        );
        return 1;
    }
    if bytes.len() as u64 > READ_LIMIT {
        let _ = writeln!(
            err,
            "tensorfold: --check-request: cannot read {path} (FileTooBig)"
        );
        return 1;
    }
    let raw = match crate::json_parse::parse_text(&bytes) {
        Ok(raw) => raw,
        Err(_) => {
            let _ = writeln!(err, "tensorfold: --check-request: {path} is not JSON");
            return 1;
        }
    };
    let is_chat = raw.as_object().is_some() && raw.get("messages").is_some();
    let verdict = check(state, is_chat, &raw);
    let report = write(path, is_chat, &verdict);
    if out.write_all(report.as_bytes()).is_err() {
        return 1;
    }
    if matches!(verdict, Verdict::Admitted { .. }) {
        0
    } else {
        1
    }
}

/// Read and check `path`: a body with "messages" as a chat completion, else as
/// a completion. 0 admitted, 1 not.
///
/// Upstream: `run` (request_check.zig:60).
pub fn run(state: &AppState, path: &str) -> u8 {
    let stdout = std::io::stdout();
    let stderr = std::io::stderr();
    let mut out = stdout.lock();
    let mut err = stderr.lock();
    let code = run_to(state, path, &mut out, &mut err);
    let _ = out.flush();
    let _ = err.flush();
    code
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// Mirrors `request_limits_test.zig:155-162`: the verdict line, then the
    /// body as the server sends it, for the five-image refusal.
    #[test]
    fn refused_report_is_the_status_line_then_the_live_body() {
        let body = json!({
            "error": {
                "message": "a request may hold at most 4 images (--vision-max-images); it has 5",
                "type": "invalid_request_error",
                "param": null,
                "code": null
            }
        });
        let got_body = serde_json::to_string(&body).unwrap();
        let verdict = Verdict::Refused {
            status: 400,
            body,
            streamed: false,
        };
        let want = format!("five.json as /v1/chat/completions: refused, HTTP 400\n{got_body}\n");
        assert_eq!(write("five.json", true, &verdict), want);
    }

    /// Port-added: the streamed refusal line omits HTTP and keeps the body
    /// after it (`request_check.zig:91-93`).
    #[test]
    fn a_streamed_refusal_names_the_error_event() {
        let verdict = Verdict::Refused {
            status: 200,
            body: json!({"error": {"message": "context_length_exceeded"}}),
            streamed: true,
        };
        assert_eq!(
            write("long.json", true, &verdict),
            "long.json as /v1/chat/completions: refused, as a stream's error event\n{\"error\":{\"message\":\"context_length_exceeded\"}}\n"
        );
    }

    /// Port-added: admitted with and without compact-at, on both routes.
    #[test]
    fn admitted_reports_tokens_limit_and_compaction() {
        let verdict = Verdict::Admitted {
            prompt_tokens: 12,
            max_tokens: 64,
            may_compact: false,
        };
        assert_eq!(
            write("a.json", true, &verdict),
            "a.json as /v1/chat/completions: admitted (12 prompt tokens, a reply of at most 64); nothing generated\n"
        );
        let compacts = Verdict::Admitted {
            prompt_tokens: 12,
            max_tokens: 64,
            may_compact: true,
        };
        assert_eq!(
            write("a.json", false, &compacts),
            "a.json as /v1/completions: admitted (12 prompt tokens, a reply of at most 64; --compact-at may compact it first); nothing generated\n"
        );
    }

    /// Port-added: compacts and both unchecked reasons, plus non-ASCII body
    /// text surviving the compact JSON encode.
    #[test]
    fn compacts_and_unchecked_reports_name_their_reason() {
        assert_eq!(
            write("wide.json", true, &Verdict::Compacts),
            "wide.json as /v1/chat/completions: over the context window; --compact-at would compact it (not run here)\n"
        );
        assert_eq!(
            write(
                "list.json",
                false,
                &Verdict::Unchecked(UNCHECKED_PROMPT_LIST.to_string())
            ),
            "list.json as /v1/completions: not checked: a list of prompts: each is rendered and checked only when served\n"
        );
        assert_eq!(
            write(
                "c.json",
                true,
                &Verdict::Unchecked(UNCHECKED_CORTHEON.to_string())
            ),
            "c.json as /v1/chat/completions: not checked: --cortheon: its program rewrites the request before the checks\n"
        );
        let verdict = Verdict::Refused {
            status: 400,
            body: json!({"error": {"message": "bad é"}}),
            streamed: false,
        };
        assert_eq!(
            write("u.json", true, &verdict),
            "u.json as /v1/chat/completions: refused, HTTP 400\n{\"error\":{\"message\":\"bad é\"}}\n"
        );
    }

    // Host walks for `request_limits_test.zig:93` and `:142`: the
    // byte-vocabulary fixture, a scripted engine with image input, and the
    // five-image/text bodies the upstream `Script` and `PartText` build.

    use crate::state::Text;
    use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};
    use tensorfold_engine::engine::{EventSink, Info, Status, SubmitError};
    use tensorfold_engine::request::Request as EngineRequest;
    use tensorfold_engine::{Engine, Id, PreparedImage, Vision};

    fn byte_tokenizer() -> tensorfold_core::Tokenizer {
        let mut cs: Vec<char> = Vec::with_capacity(256);
        let mut bs: Vec<u8> = Vec::with_capacity(256);
        for b in b'!'..=b'~' {
            bs.push(b);
        }
        for b in 0xA1..=0xACu8 {
            bs.push(b);
        }
        for b in 0xAE..=0xFFu8 {
            bs.push(b);
        }
        let mut n: u32 = 0;
        for b in 0u8..=255 {
            if bs.contains(&b) {
                cs.push(b as char);
            } else {
                bs.push(b);
                cs.push(char::from_u32(256 + n).unwrap());
                n += 1;
            }
        }
        let mut vocab = ahash::HashMap::<String, u32>::with_capacity_and_hasher(
            256,
            ahash::RandomState::default(),
        );
        for (b, c) in cs.iter().enumerate() {
            vocab.insert(c.to_string(), b as u32);
        }
        let bpe = tokenizers::models::bpe::BPE::builder()
            .vocab_and_merges(vocab, Vec::new())
            .build()
            .unwrap();
        let mut inner = tokenizers::Tokenizer::new(bpe);
        inner.with_pre_tokenizer(Some(
            tokenizers::pre_tokenizers::byte_level::ByteLevel::new(false, false, false),
        ));
        inner.with_decoder(Some(
            tokenizers::pre_tokenizers::byte_level::ByteLevel::new(false, false, true),
        ));
        tensorfold_core::Tokenizer::for_tests(inner)
    }

    fn fixture_text(tag: &str) -> Arc<Text> {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let n = NEXT.fetch_add(1, Ordering::Relaxed);
        let dir =
            std::env::temp_dir().join(format!("tf-request-check-{tag}-{}-{n}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        // One '#' placeholder per image_url part, matching upstream PartText's
        // one-token-per-part render.
        std::fs::write(
            dir.join("chat_template.jinja"),
            "{% for m in messages %}{% if m['content'] is string %}{{ m['content'] }}{% else %}{% for p in m['content'] %}{% if p['type'] == 'image_url' %}#{% endif %}{% endfor %}{% endif %}{% endfor %}",
        )
        .unwrap();
        let template = tensorfold_core::ChatTemplate::open(&dir).unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        Arc::new(Text::read(byte_tokenizer(), template, Vec::new()))
    }

    struct TestVision {
        max_images: u32,
        caps: Mutex<Vec<u32>>,
    }

    impl Vision for TestVision {
        fn prepare(
            &self,
            bytes: &[u8],
            max_tokens: u32,
        ) -> Result<PreparedImage, tensorfold_engine::vision::PrepareError> {
            self.caps.lock().unwrap().push(max_tokens);
            Ok(PreparedImage {
                pixels: Vec::new(),
                gh: 1,
                gw: 1,
                tokens: 1.min(max_tokens),
                content_size: Some([1, 1]),
                hash: u64::from(bytes.len() as u32),
                ..PreparedImage::default()
            })
        }
        fn image_token(&self) -> u32 {
            b'#' as u32
        }
        fn image_tokens(&self) -> u32 {
            8
        }
        fn max_images(&self) -> u32 {
            self.max_images
        }
    }

    struct TestEngine {
        window: u32,
        vision: Arc<TestVision>,
        submits: AtomicUsize,
    }

    impl Engine for TestEngine {
        fn info(&self) -> Info {
            Info {
                context_window: self.window,
                vision: Some(self.vision.clone()),
                ..Info::default()
            }
        }
        fn submit(
            &self,
            _id: Id,
            _request: Box<EngineRequest<'static>>,
            _sink: Box<dyn EventSink + Send>,
        ) -> Result<(), SubmitError> {
            self.submits.fetch_add(1, Ordering::SeqCst);
            Err(SubmitError::Closed)
        }
        fn cancel(&self, _id: Id) {}
        fn status(&self, _tokens: &mut [u32]) -> Status {
            Status::default()
        }
        fn memory(&self, _reset_peak: bool) -> Option<tensorfold_engine::engine::Memory> {
            None
        }
    }

    fn state_for(tag: &str, window: u32, images: u32) -> (Arc<AppState>, Arc<TestEngine>) {
        let engine = Arc::new(TestEngine {
            window,
            vision: Arc::new(TestVision {
                max_images: images,
                caps: Mutex::new(Vec::new()),
            }),
            submits: AtomicUsize::new(0),
        });
        let mut config = crate::Config::new("m".to_string());
        config.enable_thinking = false;
        config.use_drafts = false;
        let state = Arc::new(AppState::new(config).with_engine(engine.clone(), fixture_text(tag)));
        (state, engine)
    }

    fn images_body(n: usize, stream: bool) -> Value {
        let mut parts = Vec::new();
        for i in 0..n {
            parts.push(json!({
                "type": "image_url",
                "image_url": {"url": format!("data:,%FF%D8%FF{i}")},
            }));
        }
        json!({
            "model": "m",
            "stream": stream,
            "messages": [{"role": "user", "content": parts}],
        })
    }

    fn text_body(max_tokens: i64, stream: bool) -> Value {
        json!({
            "model": "m",
            "stream": stream,
            "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": "x"}],
        })
    }

    fn live_refusal(state: &AppState, raw: &Value) -> (u16, Value) {
        let refused = match crate::chat::prepare_for_check(state, raw) {
            Ok(_) => panic!("the body was prepared, not refused"),
            Err(refused) => refused,
        };
        (
            refused.status(),
            errors::wrap_error(errors::error_body(&refused, "messages")),
        )
    }

    /// Mirrors `request_limits_test.zig:93`'s `--check-request` halves: at the
    /// image limit admitted, one past refused with the listed cap's words; a
    /// one-token prompt at the reply limit admitted and one past refused by
    /// `context_length_exceeded`; `tool_choice: "required"` refused.
    ///
    /// Labelled adaptation: `/v1/models` listing is pinned by
    /// `request_limits`'s own test; this host walk drives `check` directly and
    /// asserts no engine submission.
    #[test]
    fn request_check_uses_the_listed_image_and_reply_limits_and_refuses_a_required_call() {
        let (state, engine) = state_for("limits", 64, 4);
        let at_images = images_body(4, false);
        assert!(matches!(
            check(&state, true, &at_images),
            Verdict::Admitted { .. }
        ));
        let over = match check(&state, true, &images_body(5, false)) {
            Verdict::Refused {
                status,
                body,
                streamed,
            } => {
                assert_eq!(status, 400);
                assert!(!streamed);
                body
            }
            other => panic!("expected refusal, got {other:?}"),
        };
        assert_eq!(
            over["error"]["message"],
            json!("a request may hold at most 4 images (--vision-max-images); it has 5")
        );

        let most = 63;
        let at = check(&state, true, &text_body(most, false));
        match at {
            Verdict::Admitted { max_tokens, .. } => assert_eq!(max_tokens, most as u32),
            other => panic!("expected admitted, got {other:?}"),
        }
        let past = check(&state, true, &text_body(most + 1, false));
        match past {
            Verdict::Refused {
                status,
                body,
                streamed,
            } => {
                assert_eq!(status, 400);
                assert!(!streamed);
                assert_eq!(body["error"]["code"], json!("context_length_exceeded"));
            }
            other => panic!("expected refusal, got {other:?}"),
        }

        let tools = json!({
            "model": "m",
            "tool_choice": "required",
            "messages": [{"role": "user", "content": "x"}],
            "tools": [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}],
        });
        assert!(matches!(
            check(&state, true, &tools),
            Verdict::Refused { .. }
        ));
        assert_eq!(
            engine.submits.load(Ordering::SeqCst),
            0,
            "the dry run never submits"
        );
    }

    /// Mirrors `request_limits_test.zig:142`: a 5-image body is refused with a
    /// live request's status and body, whole and streamed, and the report is
    /// the verdict line then the body; a streamed context refusal is its error
    /// event after a 200 head.
    ///
    /// Labelled adaptation: no HTTP listener or SSE socket is opened; the
    /// "live" half is the ported route prepare refusal, with the streamed
    /// context refusal checked against the same prepared error body and the
    /// `streamed`/status rules `openai.zig` uses.
    #[test]
    fn request_check_refuses_a_five_image_body_with_a_live_requests_status_and_body_whole_and_streamed()
     {
        let (state, _) = state_for("five-image", 64, 4);
        for stream in [false, true] {
            let raw = images_body(5, stream);
            let (live_status, live_body) = live_refusal(&state, &raw);
            let verdict = match check(&state, true, &raw) {
                Verdict::Refused {
                    status,
                    body,
                    streamed,
                } => {
                    assert_eq!(status, live_status);
                    assert_eq!(body, live_body);
                    assert!(!streamed);
                    Verdict::Refused {
                        status,
                        body,
                        streamed,
                    }
                }
                other => panic!("expected refusal, got {other:?}"),
            };
            let Verdict::Refused { body, .. } = &verdict else {
                unreachable!()
            };
            let encoded = serde_json::to_string(body).unwrap();
            assert!(encoded.contains("at most 4 images (--vision-max-images); it has 5"));
            assert_eq!(
                write("five.json", true, &verdict),
                format!("five.json as /v1/chat/completions: refused, HTTP 400\n{encoded}\n")
            );
        }
        let raw = text_body(64, true);
        let (_, live_body) = live_refusal(&state, &raw);
        let verdict = match check(&state, true, &raw) {
            Verdict::Refused {
                status,
                body,
                streamed,
            } => {
                assert_eq!(status, 200);
                assert!(streamed);
                assert_eq!(body, live_body);
                Verdict::Refused {
                    status,
                    body,
                    streamed,
                }
            }
            other => panic!("expected refusal, got {other:?}"),
        };
        assert_eq!(
            write("long.json", true, &verdict),
            format!(
                "long.json as /v1/chat/completions: refused, as a stream's error event\n{}\n",
                serde_json::to_string(&live_body).unwrap()
            )
        );
    }

    /// Port-added: `run_to` reads a body, reports a prompt list as unchecked,
    /// refuses missing/invalid files with upstream's lines, and admits a valid
    /// chat body without submitting.
    #[test]
    fn run_to_drives_the_dry_run_file_path_and_wordings() {
        let (state, _) = state_for("run-to", 64, 4);
        static NEXT: AtomicU64 = AtomicU64::new(0);
        let dir = std::env::temp_dir().join(format!(
            "tf-request-check-run-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let good = dir.join("good.json");
        std::fs::write(
            &good,
            r#"{"model":"m","max_tokens":2,"messages":[{"role":"user","content":"x"}]}"#,
        )
        .unwrap();
        let mut out = Vec::new();
        let mut err = Vec::new();
        let code = run_to(&state, good.to_str().unwrap(), &mut out, &mut err);
        assert_eq!(code, 0);
        assert!(err.is_empty());
        let report = String::from_utf8(out).unwrap();
        assert!(report.contains("admitted"), "{report}");
        assert!(report.contains("nothing generated"), "{report}");

        let mut out = Vec::new();
        let mut err = Vec::new();
        let list = dir.join("list.json");
        std::fs::write(&list, r#"{"model":"m","prompt":["a","b"]}"#).unwrap();
        let code = run_to(&state, list.to_str().unwrap(), &mut out, &mut err);
        assert_eq!(code, 1);
        assert_eq!(
            String::from_utf8(out).unwrap(),
            format!(
                "{} as /v1/completions: not checked: {UNCHECKED_PROMPT_LIST}\n",
                list.display()
            )
        );

        let mut out = Vec::new();
        let mut err = Vec::new();
        let bad = dir.join("bad.json");
        std::fs::write(&bad, "not json").unwrap();
        let code = run_to(&state, bad.to_str().unwrap(), &mut out, &mut err);
        assert_eq!(code, 1);
        assert_eq!(
            String::from_utf8(err).unwrap(),
            format!(
                "tensorfold: --check-request: {} is not JSON\n",
                bad.display()
            )
        );

        let missing = dir.join("missing.json");
        let mut out = Vec::new();
        let mut err = Vec::new();
        let code = run_to(&state, missing.to_str().unwrap(), &mut out, &mut err);
        assert_eq!(code, 1);
        assert_eq!(
            String::from_utf8(err).unwrap(),
            format!(
                "tensorfold: --check-request: cannot read {} (FileNotFound)\n",
                missing.display()
            )
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Port-added: `check` reports a completion prompt list as unchecked and
    /// maps a malformed body through the planning refusal shape.
    #[test]
    fn check_reports_unchecked_prompt_lists_and_plan_refusals() {
        let (state, _) = state_for("unchecked", 64, 4);
        assert_eq!(
            check(&state, false, &json!({"model": "m", "prompt": ["a", "b"]})),
            Verdict::Unchecked(UNCHECKED_PROMPT_LIST.to_string())
        );
        let verdict = check(&state, true, &json!({"model": "m", "temperature": "hot"}));
        match verdict {
            Verdict::Refused {
                status,
                body,
                streamed,
            } => {
                assert_eq!(status, 400);
                assert!(!streamed);
                assert_eq!(body["error"]["type"], json!("invalid_request_error"));
                assert!(
                    body["error"]["message"]
                        .as_str()
                        .unwrap_or("")
                        .contains("temperature")
                );
            }
            other => panic!("expected refusal, got {other:?}"),
        }
    }

    fn refused_message(verdict: Verdict) -> String {
        match verdict {
            Verdict::Refused { body, .. } => body["error"]["message"]
                .as_str()
                .unwrap_or_default()
                .to_string(),
            other => panic!("expected refusal, got {other:?}"),
        }
    }

    /// Port-added: the pure-host `openai.plan` ordering checks (`openai.zig:121-183`)
    /// at the `--check-request` dry run: object coercion, modalities, choice
    /// count, prompt-list parse (only without non-empty messages) and `n > 1`
    /// with a list precede the late `return_progress`, `cache_salt`,
    /// `kept_probs`, `completion_echo`, `parallel_tool_calls` and token-stream
    /// refusals, and the prompt-list/Cortheon unchecked verdicts still validate
    /// the whole plan first (`request_check.zig:30-33`).
    #[test]
    fn plan_ordering_checks_hold_before_and_after_the_unchecked_prompt_list_verdict() {
        let (state, engine) = state_for("plan-order", 64, 4);
        let list = json!(["a", "b"]);
        // choiceCount before prompt_list, and prompt_list before parallel_tool_calls.
        assert_eq!(
            refused_message(check(
                &state,
                false,
                &json!({"model": "m", "prompt": list, "n": 0})
            )),
            "n must be an integer between 1 and 16"
        );
        let many: Vec<String> = (0..65).map(|i| format!("p{i}")).collect();
        assert_eq!(
            refused_message(check(
                &state,
                false,
                &json!({
                    "model": "m",
                    "prompt": many,
                    "parallel_tool_calls": "yes"
                })
            )),
            "a prompt list holds at most 64 prompts"
        );
        // n > 1 with a prompt list, then streamed return_progress with one.
        assert_eq!(
            refused_message(check(
                &state,
                false,
                &json!({"model": "m", "prompt": list, "n": 2})
            )),
            "n above 1 cannot be served with a list of prompts"
        );
        assert_eq!(
            refused_message(check(
                &state,
                false,
                &json!({
                    "model": "m",
                    "prompt": list,
                    "stream": true,
                    "return_progress": true
                })
            )),
            "return_progress cannot be served with n above 1 or a list of prompts"
        );
        // parallel_tool_calls is checked before token streams; an invalid
        // token-stream version refuses before the unchecked verdict.
        assert_eq!(
            refused_message(check(
                &state,
                false,
                &json!({
                    "model": "m",
                    "prompt": list,
                    "parallel_tool_calls": "yes",
                    "stream": true,
                    "stream_options": {"tensorfold_token_stream_version": 1}
                })
            )),
            "parallel_tool_calls must be a boolean"
        );
        assert_eq!(
            refused_message(check(
                &state,
                false,
                &json!({
                    "model": "m",
                    "prompt": list,
                    "stream": true,
                    "stream_options": {"tensorfold_token_stream_version": 2}
                })
            )),
            "stream_options.tensorfold_token_stream_version must be the integer 1"
        );
        // The plan tail over a prompt list: cache_salt before kept_probs and
        // completion_echo, grammar before the rest.
        let salt = refused_message(check(
            &state,
            false,
            &json!({
                "model": "m",
                "prompt": list,
                "cache_salt": "",
                "kept_probs": "yes",
                "echo": "yes"
            }),
        ));
        assert!(salt.contains("cache_salt"), "{salt}");
        assert_eq!(
            refused_message(check(
                &state,
                false,
                &json!({"model": "m", "prompt": list, "kept_probs": "yes"})
            )),
            "kept_probs must be a boolean or null"
        );
        assert_eq!(
            refused_message(check(
                &state,
                false,
                &json!({"model": "m", "prompt": list, "echo": "yes"})
            )),
            "echo must be a boolean or null"
        );
        let grammar = refused_message(check(
            &state,
            false,
            &json!({
                "model": "m",
                "prompt": list,
                "response_format": {"type": "banana"}
            }),
        ));
        assert!(
            grammar.contains("response_format type must be"),
            "{grammar}"
        );
        // A completion with non-empty messages is not a prompt list.
        assert!(matches!(
            check(
                &state,
                false,
                &json!({
                    "model": "m",
                    "messages": [{"role": "user", "content": "x"}],
                    "prompt": list,
                    "max_tokens": 2
                })
            ),
            Verdict::Admitted { .. }
        ));
        // On the non-list path the prepare-stage grammar refusal still comes
        // before the late parallel_tool_calls plan tail; a valid body reaches
        // the late tail refusals without submitting.
        let grammar_first = refused_message(check(
            &state,
            true,
            &json!({
                "model": "m",
                "messages": [{"role": "user", "content": "x"}],
                "response_format": {"type": "banana"},
                "parallel_tool_calls": "yes"
            }),
        ));
        assert!(
            grammar_first.contains("response_format type must be"),
            "{grammar_first}"
        );
        assert_eq!(
            refused_message(check(
                &state,
                true,
                &json!({
                    "model": "m",
                    "messages": [{"role": "user", "content": "x"}],
                    "parallel_tool_calls": "yes"
                })
            )),
            "parallel_tool_calls must be a boolean"
        );
        assert_eq!(
            refused_message(check(
                &state,
                true,
                &json!({
                    "model": "m",
                    "messages": [{"role": "user", "content": "x"}],
                    "stream": true,
                    "stream_options": {"tensorfold_token_stream_version": 2}
                })
            )),
            "stream_options.tensorfold_token_stream_version must be the integer 1"
        );
        assert_eq!(
            engine.submits.load(Ordering::SeqCst),
            0,
            "the dry run never submits"
        );
    }
}
