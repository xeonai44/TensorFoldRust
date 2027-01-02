//! A checkpoint's tokenizer.json and chat template behind the server's text
//! rendering: our tokenizer and template engines.
//!
//! Port of `zig/src/server/hf_text.zig` (598 lines).
//!
//! # Port gaps
//!
//! These upstream paths are not faked; each refuses with an explicit error or
//! documented failure until its dependency lands:
//!
//! * **Kimi native renderer** (`KimiText`, `kimi_text.zig`): a `kimi_k3` or
//!   `kimi_k31` checkpoint returns `Load` with `--chat-template is
//!   unsupported` for an override, and otherwise `Load` with
//!   `cannot load Kimi tiktoken/XTML assets (KimiNativeUnsupported)`.
//! * **DeepSeek-V4.x native encoder** (`dsv41_chat`, `encoding.py`): a
//!   `deepseek_v4`/`deepseek_v41` checkpoint with no template override returns
//!   `Load` with an explicit `DeepSeekNativeUnsupported` message instead of
//!   pretending to render.
//! * **Qwen4 Ultra release tokenizer**: `hf_text_files::open_text_tokenizer`
//!   returns `Load` when the pinned release bundle loads because the port's
//!   tokenizer has no parse-from-bytes entry point.
//! * **Qwen2 slow export**: conversion runs for its refusals, but a successful
//!   conversion returns `SlowConversionUnavailable` (see `hf_text_files`).
//! * **Tokenizer memo**: upstream attaches a 64 MiB `tokenizer.Memo`; the
//!   `tokenizers` crate has no equivalent hook, so the memo is omitted.
//!
//! Upstream's fifth test (`hf_text.zig:591`) is a companion-file import block
//! (`hf_glm_vocab_test.zig`, `hf_hidden_tools_test.zig`, `hf_eos_test.zig`,
//! `hf_text_regex_test.zig`, `dory_chat_test.zig`, `deepseek_chat_test.zig`);
//! the EOS, hidden-tools and Clef regex walks live in `hf_text_walks.rs`, the
//! GLM vocabulary walk in this file's tests.

use serde_json::{Map, Value};
use std::path::Path;
use tensorfold_core::template::engine::{compile, render_marked, Diag};
use tensorfold_core::template::engine::Compiled;
use tensorfold_core::template::provenance::Span;
use tensorfold_core::tokenizer::eos;
use tensorfold_core::Tokenizer;

use crate::hf_text_files::{self, EOS_CONFIG_LIMIT, EOS_GENERATION_LIMIT, TEMPLATE_LIMIT};

/// The GLM-5.3 clear-thinking environment switch (hf_text.zig:17).
pub const CLEAR_THINKING_ENV: &str = "TF_GLM_CLEAR_THINKING";

/// ``TF_GLM_CLEAR_THINKING`` (#236): false unless 1, null unless 0 or 1; given
/// always, as TR3's template clears unset.
///
/// Upstream: `hf_text.zig:20  pub fn glmClearThinking`.
#[must_use]
pub fn glm_clear_thinking(value: Option<&str>) -> Option<bool> {
    let v = value.unwrap_or("").trim_matches([' ', '\t', '\r', '\n']);
    if v.is_empty() || v == "0" {
        return Some(false);
    }
    if v == "1" {
        Some(true)
    } else {
        None
    }
}

/// `HfText::load`'s failure; the reason is in `problem`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoadError {
    Load,
}

impl std::fmt::Display for LoadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Load")
    }
}

impl std::error::Error for LoadError {}

/// `HfText::render`'s failure; the reason is in `problem`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RenderError {
    Template,
}

impl std::fmt::Display for RenderError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Template")
    }
}

impl std::error::Error for RenderError {}

/// The options a chat render reads (upstream `model_text.RenderOptions`).
#[derive(Debug)]
pub struct RenderOptions<'a> {
    /// The offered tools (a JSON array), or None.
    pub tools: Option<&'a Value>,
    pub add_generation_prompt: bool,
    /// Also ``thinking_mode`` ("thinking" or "chat") for templates that read
    /// that switch.
    pub enable_thinking: bool,
    pub reasoning_effort: Option<&'a str>,
    /// A request's ``clear_thinking``; a GLM-5.3 template takes it over the
    /// server's.
    pub clear_thinking: Option<bool>,
    /// ``chat_template_kwargs.hidden_tools``, a list of tool names, given to
    /// the template as ``hidden_tools``.
    pub hidden_tools: Option<&'a Value>,
    /// Set to the byte where each message's own output starts.
    pub message_starts: Option<&'a mut Vec<usize>>,
}

impl Default for RenderOptions<'_> {
    fn default() -> Self {
        RenderOptions {
            tools: None,
            add_generation_prompt: true,
            enable_thinking: false,
            reasoning_effort: None,
            clear_thinking: None,
            hidden_tools: None,
            message_starts: None,
        }
    }
}

/// The rendered template text and the request byte ranges within it.
#[derive(Debug, Default)]
pub struct Rendered {
    pub text: String,
    pub spans: Vec<Span>,
}

/// The EOS resolution's refusal; upstream's `BadEos`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EosError {
    BadEos,
}

impl std::fmt::Display for EosError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("BadEos")
    }
}

impl std::error::Error for EosError {}

/// A loaded checkpoint tokenizer, chat template, special tokens and EOS ids.
///
/// Upstream: `hf_text.zig:31  pub const HfText`.
#[derive(Debug)]
pub struct HfText {
    pub tok: Tokenizer,
    pub source: String,
    pub release_tokenizer_json: Option<Vec<u8>>,
    pub native_deepseek: bool,
    pub native_inkling2: bool,
    /// TF_DSV41_SCHEMA_PROMPT: kept for parity; the native renderer is a gap.
    pub schema_prompt: bool,
    /// The chat template is --chat-template's file.
    pub overridden: bool,
    /// A native DeepSeek checkpoint's own Jinja, which its encoder replaces.
    pub unread_template: bool,
    /// GLM-5.3's, given to its template on every render.
    pub clear_thinking: Option<bool>,
    pub tool_source: String,
    pub compiled: Option<Compiled>,
    pub tool_compiled: Option<Compiled>,
    pub specials: Value,
    pub eos: Vec<u32>,
    /// The post-processor's tokens before a text (add_special_tokens).
    pub prefix: Vec<u32>,
    pub suffix: Vec<u32>,
}

/// The tokenizer.json a `loadTokenizer` path names: the path itself when it
/// ends in `.json`, else `path/tokenizer.json`.
fn tokenizer_json_file(path: &Path) -> std::path::PathBuf {
    if path
        .extension()
        .is_some_and(|extension| extension == "json")
    {
        path.to_path_buf()
    } else {
        path.join("tokenizer.json")
    }
}

/// The first Split regex in a pre-tokenizer or its sequence, as a mutable JSON
/// value ready to be replaced (`tokenizer.zig:547  firstSplit`).
fn first_split_regex_mut(pre: &mut Value) -> Option<&mut Value> {
    let object = pre.as_object_mut()?;
    if object.get("type").and_then(Value::as_str) == Some("Split") {
        let pattern = object.get_mut("pattern")?.as_object_mut()?;
        return pattern.get_mut("Regex");
    }
    if object.get("type").and_then(Value::as_str) == Some("Sequence") {
        for step in object.get_mut("pretokenizers")?.as_array_mut()? {
            if let Some(found) = first_split_regex_mut(step) {
                return Some(found);
            }
        }
    }
    None
}

/// Replaces `tokenizer.json`'s first Split regex with `pattern`, returning a
/// tokenizer rebuilt from the edited document. Refusal names follow
/// `overrideSplit`'s Zig errors (`NoSplitRegex`, `UnsupportedRegex`,
/// `RegexBudget`).
fn override_split_regex(path: &Path, pattern: &str) -> Result<Tokenizer, &'static str> {
    let file = tokenizer_json_file(path);
    let bytes = std::fs::read(&file).map_err(|_| "InvalidTokenizer")?;
    let mut doc: Value = serde_json::from_slice(&bytes).map_err(|_| "InvalidTokenizer")?;
    let Some(slot) = doc
        .get_mut("pre_tokenizer")
        .and_then(first_split_regex_mut)
    else {
        return Err("NoSplitRegex");
    };
    tensorfold_core::tokenizer::regex::Regex::compile(pattern).map_err(|error| match error {
        tensorfold_core::tokenizer::regex::Error::UnsupportedRegex => "UnsupportedRegex",
        tensorfold_core::tokenizer::regex::Error::RegexBudget => "RegexBudget",
        tensorfold_core::tokenizer::regex::Error::OutOfMemory => "OutOfMemory",
    })?;
    *slot = Value::String(pattern.to_string());
    let text = serde_json::to_string(&doc).map_err(|_| "InvalidTokenizer")?;
    tensorfold_core::tokenizer::open_fallback::from_json(&text)
        .map_err(|_| "InvalidTokenizer")
}

/// The tokenizer.json's dense id bound: highest model/added id plus one.
/// Upstream's `id_to_token.tokens.items.len` is this table's length.
fn dense_token_count(path: &Path) -> Option<usize> {
    let file = tokenizer_json_file(path);
    let bytes = std::fs::read(&file).ok()?;
    let doc: Value = serde_json::from_slice(&bytes).ok()?;
    let mut max: Option<u64> = None;
    let mut take_id = |id: u64| {
        max = Some(max.map_or(id, |m| m.max(id)));
    };
    if let Some(vocab) = doc.get("model").and_then(|m| m.get("vocab")) {
        match vocab {
            Value::Object(map) => {
                for id in map.values() {
                    if let Some(id) = id.as_u64() {
                        take_id(id);
                    }
                }
            }
            Value::Array(items) => {
                for item in items {
                    if let Some(id) = item.get("id").and_then(Value::as_u64) {
                        take_id(id);
                    }
                }
            }
            _ => {}
        }
    }
    if let Some(added) = doc.get("added_tokens").and_then(Value::as_array) {
        for token in added {
            if let Some(id) = token.get("id").and_then(Value::as_u64) {
                take_id(id);
            }
        }
    }
    let max = usize::try_from(max?.checked_add(1)?).ok()?;
    Some(max)
}

impl HfText {
    fn empty(tok: Tokenizer) -> HfText {
        HfText {
            tok,
            source: String::new(),
            release_tokenizer_json: None,
            native_deepseek: false,
            native_inkling2: false,
            schema_prompt: true,
            overridden: false,
            unread_template: false,
            clear_thinking: None,
            tool_source: String::new(),
            compiled: None,
            tool_compiled: None,
            specials: Value::Null,
            eos: Vec::new(),
            prefix: Vec::new(),
            suffix: Vec::new(),
        }
    }

    /// Loads `dir`'s tokenizer.json, chat template, special tokens, eos ids;
    /// failure reason in `problem`.
    ///
    /// Upstream: `hf_text.zig:53  pub fn load`.
    ///
    /// # Errors
    /// [`LoadError::Load`] with the reason in `problem`.
    pub fn load(
        dir: &Path,
        template_override: Option<&Path>,
        problem: &mut String,
    ) -> Result<HfText, LoadError> {
        let probe = hf_text_files::read_json(dir, "config.json");
        if let Some(kind) = probe.get("model_type").and_then(Value::as_str) {
            if kind == "kimi_k3" || kind == "kimi_k31" {
                if template_override.is_some() {
                    *problem =
                        "Kimi uses the release XTML renderer; --chat-template is unsupported".into();
                    return Err(LoadError::Load);
                }
                // Documented gap: KimiText (tiktoken/XTML) is not ported.
                *problem =
                    "cannot load Kimi tiktoken/XTML assets (KimiNativeUnsupported)".into();
                return Err(LoadError::Load);
            }
        }
        let lookup_dir = tensorfold_zonos3::release::tokenizer_at(dir);
        let opened = hf_text_files::open_text_tokenizer(&lookup_dir, dir, &probe, problem)
            .map_err(|_| LoadError::Load)?;
        let token_count =
            dense_token_count(&opened.path).unwrap_or_else(|| opened.tok.vocab_size());
        let hf_text_files::Opened { tok, release, path } = opened;
        let release_tokenizer_json = release.as_ref().map(|bundle| bundle.json.clone());
        let mut t = HfText::empty(tok);
        t.release_tokenizer_json = release_tokenizer_json;
        let config = hf_text_files::read_json(dir, "tokenizer_config.json");
        // a Clef checkpoint's tokenizer splits words with the regex this field
        // publishes, not tokenizer.json's
        let clef = dir.join("joint_head_config.json").exists();
        if clef {
            if let Some(re) = config.get("pretokenize_regex") {
                if !re.is_string() || re.as_str().is_none_or(str::is_empty) {
                    *problem = "tokenizer_config.json pretokenize_regex is not a non-empty string".into();
                    return Err(LoadError::Load);
                }
                let pattern = re.as_str().unwrap_or("");
                match override_split_regex(&path, pattern) {
                    Ok(overridden) => t.tok = overridden,
                    Err(name) => {
                        *problem = format!(
                            "tokenizer_config.json pretokenize_regex cannot replace the Split pattern ({name})"
                        );
                        return Err(LoadError::Load);
                    }
                }
            }
        }
        let model_config = match hf_text_files::read_eos_json(dir, "config.json", EOS_CONFIG_LIMIT)
        {
            Ok(doc) => doc,
            Err(error) => {
                *problem = format!("cannot read config.json EOS ({error})");
                return Err(LoadError::Load);
            }
        };
        let generation =
            match hf_text_files::read_eos_json(dir, "generation_config.json", EOS_GENERATION_LIMIT)
            {
                Ok(doc) => doc,
                Err(error) => {
                    *problem = format!("cannot read generation_config.json EOS ({error})");
                    return Err(LoadError::Load);
                }
            };
        if let Some(kind) = model_config
            .get("model_type")
            .and_then(Value::as_str)
        {
            // Inkling 2's model types (families/inkling2/config.zig): an
            // override keeps the model's reply blocks
            t.native_inkling2 = kind == "inkling2" || kind == "inkling2_loop";
            if template_override.is_none() && (kind == "deepseek_v4" || kind == "deepseek_v41") {
                t.native_deepseek = true;
                // Documented gap: the DeepSeek-V4.x native encoder is not ported.
                *problem = "cannot use the DeepSeek-V4.x native encoder (encoding.py) (DeepSeekNativeUnsupported)".into();
                return Err(LoadError::Load);
            }
            let glm = kind == "glm5_next" || kind == "glm_moe_dsa";
            if glm {
                // Flash keeps its vocabulary in text_config; full GLM's engine
                // reads only the root
                let nested = if kind == "glm5_next" {
                    model_config.get("text_config")
                } else {
                    None
                };
                let target = nested
                    .filter(|value| value.is_object())
                    .unwrap_or(&model_config);
                if let Some(size) = target
                    .get("vocab_size")
                    .and_then(Value::as_i64)
                    .filter(|size| *size > 0)
                {
                    let vocab = usize::try_from(size).unwrap_or(usize::MAX);
                    // padded embeddings are normal (Flash: 154856 tokens,
                    // 154880 rows); refuse only ids past them
                    if token_count > vocab {
                        *problem = format!(
                            "GLM tokenizer has more tokens than the model vocabulary: tokenizer {token_count}, model {vocab}"
                        );
                        return Err(LoadError::Load);
                    }
                }
                if kind == "glm5_next" {
                    let value = std::env::var(CLEAR_THINKING_ENV).ok();
                    let Some(clear) = glm_clear_thinking(value.as_deref()) else {
                        *problem = format!(
                            "{CLEAR_THINKING_ENV}={}: expected 0 or 1",
                            value.as_deref().unwrap_or("")
                        );
                        return Err(LoadError::Load);
                    };
                    t.clear_thinking = Some(clear);
                }
            }
        }
        if let Some(path) = template_override {
            match hf_text_files::read_limited(path, TEMPLATE_LIMIT) {
                Ok(bytes) => t.source = String::from_utf8_lossy(&bytes).into_owned(),
                Err(error) => {
                    *problem = format!("cannot read chat template override ({error})");
                    return Err(LoadError::Load);
                }
            }
            t.overridden = true;
        } else {
            t.read_templates(dir, &config);
        }
        if template_override.is_none() && t.source.is_empty() {
            if let Some(bundle) = &release {
                t.source = String::from_utf8_lossy(&bundle.jinja).into_owned();
            }
        }
        if template_override.is_none() {
            if let Some(built) = crate::hf_text_parse::built_in(&model_config, &t.source) {
                t.source = built.to_string();
            }
        }
        t.specials = hf_text_files::specials_of(&config);
        match eos_ids(&t.tok, &model_config, &generation, &config, token_count) {
            Ok(ids) => t.eos = ids,
            Err(error) => {
                *problem = format!("invalid checkpoint EOS ({error})");
                return Err(LoadError::Load);
            }
        }
        t.read_post_processor(dir);
        if !t.source.is_empty() {
            let mut diag = Diag::default();
            match compile(t.source.as_bytes(), Some(&mut diag)) {
                Ok(compiled) => t.compiled = Some(compiled),
                Err(_) => {
                    *problem = format!(
                        "the chat template does not compile: {} (TemplateFailed)",
                        diag.msg
                    );
                    return Err(LoadError::Load);
                }
            }
        }
        if !t.tool_source.is_empty() {
            t.tool_compiled = compile(t.tool_source.as_bytes(), None).ok();
        }
        Ok(t)
    }

    /// chat_template.jinja, else chat_template.json, else
    /// tokenizer_config.json's (named: "default", and "tool_use").
    ///
    /// Upstream: `hf_text.zig:175  fn readTemplates`.
    fn read_templates(&mut self, dir: &Path, config: &Value) {
        let jinja = dir.join("chat_template.jinja");
        if let Ok(bytes) = hf_text_files::read_limited(&jinja, TEMPLATE_LIMIT) {
            self.source = String::from_utf8_lossy(&bytes).into_owned();
            return;
        }
        let sidecar = hf_text_files::read_json(dir, "chat_template.json");
        if let Some(s) = sidecar.get("chat_template").and_then(Value::as_str) {
            self.source = s.to_string();
            return;
        }
        let Some(found) = config.get("chat_template") else {
            return;
        };
        match found {
            Value::String(s) => self.source = s.clone(),
            Value::Array(list) => {
                for entry in list {
                    let (Some(name), Some(body)) = (
                        entry.get("name").and_then(Value::as_str),
                        entry.get("template").and_then(Value::as_str),
                    ) else {
                        continue;
                    };
                    if name == "default" {
                        self.source = body.to_string();
                    }
                    if name == "tool_use" {
                        self.tool_source = body.to_string();
                    }
                }
            }
            Value::Object(object) => {
                if let Some(d) = object.get("default").and_then(Value::as_str) {
                    self.source = d.to_string();
                }
                if let Some(d) = object.get("tool_use").and_then(Value::as_str) {
                    self.tool_source = d.to_string();
                }
            }
            _ => {}
        }
    }

    /// The tokens ``add_special_tokens`` adds: TemplateProcessing's single
    /// template, or Bert and Roberta's cls and sep.
    ///
    /// Upstream: `hf_text.zig:230  fn readPostProcessor`.
    fn read_post_processor(&mut self, dir: &Path) {
        let doc = hf_text_files::read_json(dir, "tokenizer.json");
        let Some(pp) = doc.get("post_processor") else {
            return;
        };
        let mut prefix = Vec::new();
        let mut suffix = Vec::new();
        add_processor(pp, &mut prefix, &mut suffix);
        self.prefix = prefix;
        self.suffix = suffix;
    }

    /// Renders `messages` with the checkpoint's compiled template.
    ///
    /// Upstream: `hf_text.zig:416  fn renderFn`.
    ///
    /// # Errors
    /// [`RenderError::Template`] with the reason in `problem`.
    pub fn render(
        &self,
        messages: &Value,
        options: RenderOptions<'_>,
        problem: &mut String,
    ) -> Result<Rendered, RenderError> {
        let RenderOptions {
            tools,
            add_generation_prompt,
            enable_thinking,
            reasoning_effort,
            clear_thinking,
            hidden_tools,
            message_starts,
        } = options;
        let compiled = if tools.is_some() {
            self.tool_compiled.as_ref().or(self.compiled.as_ref())
        } else {
            self.compiled.as_ref()
        };
        let Some(compiled) = compiled else {
            if self.native_deepseek {
                // Documented gap: the DeepSeek-V4.x native renderer is not ported.
                *problem =
                    "the DeepSeek-V4.x encoder (encoding.py) is not ported in this build".into();
                return Err(RenderError::Template);
            }
            *problem =
                "this checkpoint has no chat template: send a completion prompt instead".into();
            return Err(RenderError::Template);
        };
        let mut globals = Map::new();
        if let Value::Object(specials) = &self.specials {
            for (key, value) in specials {
                globals.insert(key.clone(), value.clone());
            }
        }
        globals.insert(
            "thinking_mode".into(),
            Value::String(if enable_thinking { "thinking" } else { "chat" }.into()),
        );
        let mut context = Map::new();
        context.insert("enable_thinking".into(), Value::Bool(enable_thinking));
        if let Some(effort) = reasoning_effort {
            context.insert("reasoning_effort".into(), Value::String(effort.into()));
        }
        if let Some(clear) = self.clear_thinking {
            context.insert(
                "clear_thinking".into(),
                Value::Bool(clear_thinking.unwrap_or(clear)),
            );
        }
        if let Some(names) = hidden_tools {
            context.insert("hidden_tools".into(), names.clone());
        }
        let tools_value = tools.cloned().unwrap_or(Value::Null);
        let mut diag = Diag::default();
        let out = render_marked(
            compiled,
            messages,
            &tools_value,
            &Value::Object(context),
            &Value::Object(globals),
            add_generation_prompt,
            Some(&mut diag),
            message_starts,
        )
        .map_err(|_| {
            *problem = diag.msg;
            RenderError::Template
        })?;
        Ok(Rendered {
            text: String::from_utf8_lossy(&out.s).into_owned(),
            spans: out.spans,
        })
    }

    /// What renders chat, for the start-up line: an operator sees when a
    /// checkpoint's own Jinja goes unused.
    ///
    /// Upstream: `hf_text.zig:375  pub fn renderer`.
    #[must_use]
    pub fn renderer(&self) -> &'static str {
        if self.native_deepseek {
            return if self.unread_template {
                "the DeepSeek-V4.x encoder (encoding.py); the checkpoint's own chat template is not used, --chat-template FILE uses it"
            } else {
                "the DeepSeek-V4.x encoder (encoding.py)"
            };
        }
        if self.overridden {
            return "the --chat-template file";
        }
        if self.release_tokenizer_json.is_some() {
            return "the Qwen4 Ultra release assets or checkpoint override";
        }
        if !self.source.is_empty() || !self.tool_source.is_empty() {
            "the checkpoint's"
        } else {
            "none: chat requests are refused, completion prompts are served"
        }
    }
}

/// Shared model/generation EOS, plus the tokenizer's chat end when declared.
///
/// Upstream: `hf_text.zig:211  fn eosIds`.
fn eos_ids(
    tok: &Tokenizer,
    model: &Value,
    generation: &Value,
    config: &Value,
    vocab: usize,
) -> Result<Vec<u32>, EosError> {
    let bound = eos::vocabulary(model, vocab).map_err(|_| EosError::BadEos)?;
    let mut out = eos::resolve(model, generation, vocab).map_err(|_| EosError::BadEos)?;
    if let Some(e) = config.get("eos_token") {
        let piece = match e {
            Value::String(value) => value.as_str(),
            Value::Object(object) => object
                .get("content")
                .and_then(Value::as_str)
                .unwrap_or(""),
            _ => "",
        };
        if let Some(id) = tok.special_token_id(piece) {
            eos::append_id(&mut out, id, bound).map_err(|_| EosError::BadEos)?;
        }
    }
    Ok(out)
}

/// Upstream: `hf_text.zig:241  fn addProcessor`.
fn add_processor(pp: &Value, prefix: &mut Vec<u32>, suffix: &mut Vec<u32>) {
    let Some(object) = pp.as_object() else {
        return;
    };
    let Some(kind) = object.get("type").and_then(Value::as_str) else {
        return;
    };
    if kind == "Sequence" {
        if let Some(list) = object.get("processors").and_then(Value::as_array) {
            for processor in list {
                add_processor(processor, prefix, suffix);
            }
        }
        return;
    }
    if kind == "BertProcessing" || kind == "RobertaProcessing" {
        if let Some(c) = object.get("cls").and_then(Value::as_array) {
            if c.len() == 2 {
                if let Some(id) = c[1].as_u64().and_then(|id| u32::try_from(id).ok()) {
                    prefix.push(id);
                }
            }
        }
        if let Some(s) = object.get("sep").and_then(Value::as_array) {
            if s.len() == 2 {
                if let Some(id) = s[1].as_u64().and_then(|id| u32::try_from(id).ok()) {
                    suffix.push(id);
                }
            }
        }
        return;
    }
    if kind != "TemplateProcessing" {
        return;
    }
    let (Some(single), Some(specials)) = (
        object.get("single").and_then(Value::as_array),
        object.get("special_tokens").and_then(Value::as_object),
    ) else {
        return;
    };
    let mut after = false;
    for piece in single {
        let Some(piece) = piece.as_object() else {
            continue;
        };
        if piece.contains_key("Sequence") {
            after = true;
            continue;
        }
        let Some(st) = piece.get("SpecialToken").and_then(Value::as_object) else {
            continue;
        };
        let Some(id) = st.get("id").and_then(Value::as_str) else {
            continue;
        };
        let Some(entry) = specials.get(id).and_then(Value::as_object) else {
            continue;
        };
        let Some(ids) = entry.get("ids").and_then(Value::as_array) else {
            continue;
        };
        for x in ids {
            if let Some(id) = x.as_u64().and_then(|id| u32::try_from(id).ok()) {
                if after {
                    suffix.push(id);
                } else {
                    prefix.push(id);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct TmpDir(PathBuf);

    impl TmpDir {
        fn new() -> TmpDir {
            static NEXT: AtomicUsize = AtomicUsize::new(0);
            let path = std::env::temp_dir().join(format!(
                "tf-hf-text-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            let _ = std::fs::remove_dir_all(&path);
            std::fs::create_dir_all(&path).expect("temp dir");
            TmpDir(path)
        }
    }

    impl Drop for TmpDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    const MINI_TOKENIZER: &str =
        r#"{"model":{"type":"BPE","vocab":{"H":0},"merges":[]},"added_tokens":[]}"#;

    /// Mirrors `hf_text.zig:445`: model EOS does not hide a different tokenizer
    /// chat end. Adaptation: a small tokenizer file with `<|im_end|>` at 127906
    /// (full added-token fields, as the tokenizers crate requires) and the model
    /// EOS id 127900 instead of 248044 (vocab 128000 instead of 248047).
    #[test]
    fn model_eos_does_not_hide_a_different_tokenizer_chat_end() {
        let tmp = TmpDir::new();
        std::fs::write(
            tmp.0.join("tokenizer.json"),
            r#"{"version":"1.0","truncation":null,"padding":null,"normalizer":null,"pre_tokenizer":null,"post_processor":null,"decoder":null,
                "added_tokens":[{"id":127901,"content":"<|endoftext|>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true},
                {"id":127906,"content":"<|im_end|>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}],
                "model":{"type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":null,"end_of_word_suffix":null,"fuse_unk":false,"byte_fallback":false,"vocab":{"H":0,"O":1,"K":2,"<|endoftext|>":127901,"<|im_end|>":127906},"merges":[]}}"#,
        )
        .unwrap();
        let tok = Tokenizer::open(&tmp.0).expect("tokenizer");
        let t = HfText::empty(tok);
        let parse = |text: &str| -> Value { serde_json::from_str(text).expect("json") };
        let model = parse(r#"{"text_config":{"eos_token_id":127900}}"#);
        let config = parse(r#"{"eos_token":"<|im_end|>"}"#);
        assert_eq!(
            eos_ids(&t.tok, &model, &Value::Null, &config, 128000).unwrap(),
            vec![127900, 127906]
        );
        let same = parse(r#"{"eos_token_id":[127906]}"#);
        assert_eq!(
            eos_ids(&t.tok, &same, &Value::Null, &config, 128000).unwrap(),
            vec![127906]
        );
        let added = parse(r#"{"eos_token":{"content":"<|im_end|>"}}"#);
        assert_eq!(
            eos_ids(&t.tok, &model, &Value::Null, &added, 128000).unwrap(),
            vec![127900, 127906]
        );
        assert_eq!(
            eos_ids(&t.tok, &Value::Null, &Value::Null, &config, 128000).unwrap(),
            vec![127906]
        );
    }

    /// Mirrors `hf_text.zig:485`: explicit template overrides checkpoint
    /// templates including tool prompts and fails closed.
    #[test]
    fn explicit_template_overrides_checkpoint_templates_including_tool_prompts_and_fails_closed() {
        let tmp = TmpDir::new();
        let dir = &tmp.0;
        std::fs::write(dir.join("tokenizer.json"), MINI_TOKENIZER).unwrap();
        std::fs::write(
            dir.join("tokenizer_config.json"),
            r#"{"chat_template":{"default":"default{{ messages[0].content }}","tool_use":"tools{{ messages[0].content }}"}}"#,
        )
        .unwrap();
        let path = dir.join("override.jinja");
        let mut problem = String::new();
        let messages: Value =
            serde_json::from_str(r#"[{"role":"user","content":"H"}]"#).unwrap();
        let empty_tools = Value::Array(Vec::new());
        let named = HfText::load(dir, None, &mut problem).expect("named templates");
        assert_eq!(
            named
                .render(&messages, RenderOptions::default(), &mut problem)
                .unwrap()
                .text,
            "defaultH"
        );
        assert_eq!(
            named
                .render(
                    &messages,
                    RenderOptions {
                        tools: Some(&empty_tools),
                        ..Default::default()
                    },
                    &mut problem
                )
                .unwrap()
                .text,
            "toolsH"
        );
        std::fs::write(&path, "override{{ messages[0].content }}").unwrap();
        let tool_override = HfText::load(dir, Some(&path), &mut problem).expect("override");
        assert_eq!(
            tool_override
                .render(
                    &messages,
                    RenderOptions {
                        tools: Some(&empty_tools),
                        ..Default::default()
                    },
                    &mut problem
                )
                .unwrap()
                .text,
            "overrideH"
        );
        std::fs::write(dir.join("chat_template.jinja"), "sidecar{{ messages[0].content }}")
            .unwrap();
        let sidecar = HfText::load(dir, None, &mut problem).expect("sidecar");
        assert_eq!(
            sidecar
                .render(&messages, RenderOptions::default(), &mut problem)
                .unwrap()
                .text,
            "sidecarH"
        );
        let overridden = HfText::load(dir, Some(&path), &mut problem).expect("override again");
        assert_eq!(
            overridden
                .render(&messages, RenderOptions::default(), &mut problem)
                .unwrap()
                .text,
            "overrideH"
        );
        assert_eq!(
            overridden
                .render(
                    &messages,
                    RenderOptions {
                        tools: Some(&empty_tools),
                        ..Default::default()
                    },
                    &mut problem
                )
                .unwrap()
                .text,
            "overrideH"
        );
        let missing = dir.join("missing.jinja");
        assert!(matches!(
            HfText::load(dir, Some(&missing), &mut problem),
            Err(LoadError::Load)
        ));
        std::fs::write(&path, "{% unknown %}").unwrap();
        assert!(matches!(
            HfText::load(dir, Some(&path), &mut problem),
            Err(LoadError::Load)
        ));
        std::fs::write(&path, "").unwrap();
        let empty = HfText::load(dir, Some(&path), &mut problem).expect("empty override");
        assert!(matches!(
            empty.render(&messages, RenderOptions::default(), &mut problem),
            Err(RenderError::Template)
        ));
    }

    /// Mirrors `hf_text.zig:529`: GLM-5.3 gives its template clear_thinking:
    /// earlier reasoning kept unless TF_GLM_CLEAR_THINKING=1.
    #[test]
    fn glm_5_3_gives_its_template_clear_thinking_earlier_reasoning_kept_unless_tf_glm_clear_thinking_is_1()
    {
        assert_eq!(glm_clear_thinking(None), Some(false));
        assert_eq!(glm_clear_thinking(Some(" ")), Some(false));
        assert_eq!(glm_clear_thinking(Some("0")), Some(false));
        assert_eq!(glm_clear_thinking(Some("1\n")), Some(true));
        for bad in ["true", "2", "yes"] {
            assert_eq!(glm_clear_thinking(Some(bad)), None);
        }
        let tmp = TmpDir::new();
        let dir = &tmp.0;
        std::fs::write(dir.join("tokenizer.json"), MINI_TOKENIZER).unwrap();
        // the template's first revision (the TR3 checkpoint's): reasoning kept
        // only when clear_thinking is false
        std::fs::write(
            dir.join("chat_template.jinja"),
            r#"{%- for m in messages -%}{%- if (clear_thinking is defined and not clear_thinking) and m.reasoning_content is defined -%}[{{ m.reasoning_content }}]{%- endif -%}{{ m.content }}{%- endfor -%}"#,
        )
        .unwrap();
        let mut problem = String::new();
        let messages: Value = serde_json::from_str(
            r#"[{"role":"user","content":"u"},{"role":"assistant","content":"a","reasoning_content":"r"},{"role":"user","content":"v"}]"#,
        )
        .unwrap();
        // no config.json: not GLM, nothing given
        let other = HfText::load(dir, None, &mut problem).expect("other template");
        assert_eq!(other.clear_thinking, None);
        assert_eq!(
            other
                .render(&messages, RenderOptions::default(), &mut problem)
                .unwrap()
                .text,
            "uav"
        );
        std::fs::write(dir.join("config.json"), r#"{"model_type":"glm5_next"}"#).unwrap();
        let mut glm = HfText::load(dir, None, &mut problem).expect("GLM template");
        if std::env::var(CLEAR_THINKING_ENV).is_err() {
            assert_eq!(glm.clear_thinking, Some(false));
        }
        glm.clear_thinking = Some(false);
        assert_eq!(
            glm.render(&messages, RenderOptions::default(), &mut problem)
                .unwrap()
                .text,
            "u[r]av"
        );
        glm.clear_thinking = Some(true);
        assert_eq!(
            glm.render(&messages, RenderOptions::default(), &mut problem)
                .unwrap()
                .text,
            "uav"
        );
        // a request's clear_thinking wins either way; other families never
        // hear it
        assert_eq!(
            glm.render(
                &messages,
                RenderOptions {
                    clear_thinking: Some(false),
                    ..Default::default()
                },
                &mut problem
            )
            .unwrap()
            .text,
            "u[r]av"
        );
        glm.clear_thinking = Some(false);
        assert_eq!(
            glm.render(
                &messages,
                RenderOptions {
                    clear_thinking: Some(true),
                    ..Default::default()
                },
                &mut problem
            )
            .unwrap()
            .text,
            "uav"
        );
        assert_eq!(
            other
                .render(
                    &messages,
                    RenderOptions {
                        clear_thinking: Some(false),
                        ..Default::default()
                    },
                    &mut problem
                )
                .unwrap()
                .text,
            "uav"
        );
    }

    /// Mirrors `hf_text.zig:571`: chat_template_kwargs.clear_thinking: a bool,
    /// null as unset, anything else refused.
    #[test]
    fn chat_template_kwargs_clear_thinking_a_bool_null_as_unset_anything_else_refused() {
        let cases: [(&str, Option<bool>); 4] = [
            ("{}", None),
            (r#"{"chat_template_kwargs":{"clear_thinking":null}}"#, None),
            (r#"{"chat_template_kwargs":{"clear_thinking":true}}"#, Some(true)),
            (
                r#"{"chat_template_kwargs":{"clear_thinking":false,"enable_thinking":true}}"#,
                Some(false),
            ),
        ];
        for (body, want) in cases {
            let value: Value = serde_json::from_str(body).unwrap();
            let thinking = crate::fields::thinking_fields(&value, &[]).expect(body);
            assert_eq!(thinking.clear, want, "{body}");
        }
        for bad in ["1", "\"true\"", "{}"] {
            let body = format!("{{\"chat_template_kwargs\":{{\"clear_thinking\":{bad}}}}}");
            let value: Value = serde_json::from_str(&body).unwrap();
            let err = crate::fields::thinking_fields(&value, &[]).unwrap_err();
            assert_eq!(
                err,
                "chat_template_kwargs.clear_thinking must be true or false"
            );
        }
    }

    /// Port-added: renders with tools, add_generation_prompt, enable_thinking,
    /// reasoning_effort, hidden_tools and specials globals, pinning the
    /// render walk's context and globals (hf_text.zig:416 renderFn).
    #[test]
    fn render_passes_template_options_and_specials_as_globals() {
        let tmp = TmpDir::new();
        let dir = &tmp.0;
        std::fs::write(dir.join("tokenizer.json"), MINI_TOKENIZER).unwrap();
        std::fs::write(
            dir.join("tokenizer_config.json"),
            r#"{"eos_token":"<eos>","chat_template":"{{ thinking_mode }}|{{ enable_thinking }}|{{ reasoning_effort }}|{{ hidden_tools|join(\",\") }}|{{ add_generation_prompt }}|{% if tools %}{{ tools|length }}{% else %}no-tools{% endif %}"}"#,
        )
        .unwrap();
        let mut problem = String::new();
        let text = HfText::load(dir, None, &mut problem).expect("template");
        assert_eq!(text.specials["eos_token"], Value::String("<eos>".into()));
        let messages = Value::Array(vec![]);
        let tools = serde_json::json!([{"type":"function"}]);
        let hidden = serde_json::json!(["search", "read"]);
        let mut starts = Vec::new();
        let out = text
            .render(
                &messages,
                RenderOptions {
                    tools: Some(&tools),
                    add_generation_prompt: false,
                    enable_thinking: true,
                    reasoning_effort: Some("high"),
                    hidden_tools: Some(&hidden),
                    message_starts: Some(&mut starts),
                    ..Default::default()
                },
                &mut problem,
            )
            .expect("render");
        assert_eq!(out.text, "thinking|True|high|search,read|False|1");
        let out = text
            .render(
                &messages,
                RenderOptions {
                    tools: None,
                    add_generation_prompt: true,
                    enable_thinking: false,
                    ..Default::default()
                },
                &mut problem,
            )
            .expect("render default");
        assert_eq!(out.text, "chat|False|||True|no-tools");
    }

    /// Mirrors `hf_glm_vocab_test.zig:15` test "GLM embedding: a tokenizer
    /// larger than the model vocabulary refuses startup; padded vocabularies
    /// load". Labelled adaptation: the temp dir replaces `std.testing.tmpDir`
    /// and the `refuses` helper is a local closure over `problem`.
    #[test]
    fn glm_embedding_a_tokenizer_larger_than_the_model_vocabulary_refuses_startup_padded_vocabularies_load()
    {
        const TOO_MANY: &str = "more tokens than the model vocabulary";
        let tmp = TmpDir::new();
        let dir = &tmp.0;
        std::fs::write(
            dir.join("tokenizer.json"),
            r#"{"model":{"type":"BPE","vocab":{"H":0,"I":1},"merges":[]},"added_tokens":[]}"#,
        )
        .unwrap();
        let mut problem = String::new();
        let refuses = |dir: &Path, problem: &mut String| {
            match HfText::load(dir, None, problem) {
                Ok(text) => panic!(
                    "loaded a tokenizer larger than the model vocabulary: {:?}",
                    text.tok.vocab_size()
                ),
                Err(LoadError::Load) => {}
            }
            assert!(
                problem.contains(TOO_MANY),
                "the refusal names the vocabulary: {problem}"
            );
        };
        // Flash reads text_config: two tokens against one embedding row
        // refuse; equal and padded rows load
        std::fs::write(
            dir.join("config.json"),
            r#"{"model_type":"glm5_next","text_config":{"vocab_size":1}}"#,
        )
        .unwrap();
        refuses(dir, &mut problem);
        for config in [
            r#"{"model_type":"glm5_next","text_config":{"vocab_size":2}}"#,
            r#"{"model_type":"glm5_next","text_config":{"vocab_size":3}}"#,
        ] {
            std::fs::write(dir.join("config.json"), config).unwrap();
            problem.clear();
            let valid = HfText::load(dir, None, &mut problem).expect("padded vocabulary loads");
            assert_eq!(valid.tok.vocab_size(), 2);
        }
        // full GLM sizes its embedding from the root: a nested or empty
        // text_config must not hide a short root
        for config in [
            r#"{"model_type":"glm_moe_dsa","vocab_size":1}"#,
            r#"{"model_type":"glm_moe_dsa","vocab_size":1,"text_config":{"vocab_size":2}}"#,
            r#"{"model_type":"glm_moe_dsa","vocab_size":1,"text_config":{}}"#,
        ] {
            std::fs::write(dir.join("config.json"), config).unwrap();
            problem.clear();
            refuses(dir, &mut problem);
        }
        std::fs::write(
            dir.join("config.json"),
            r#"{"model_type":"glm_moe_dsa","vocab_size":3,"text_config":{"vocab_size":1}}"#,
        )
        .unwrap();
        problem.clear();
        let full = HfText::load(dir, None, &mut problem).expect("root vocabulary rules");
        assert_eq!(full.tok.vocab_size(), 2);
    }
}
