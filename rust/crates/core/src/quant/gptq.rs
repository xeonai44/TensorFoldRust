//! AutoGPTQ v1 weights: the dialect's constants, its rules and the rule
//! matcher.
//!
//! Port of `zig/src/core/quant/gptq.zig:14-179, 182-216` (the constants,
//! `Kind`/`Rule`, the config admission and the Python-`re.match`-shaped
//! matcher). The stored tensors and the fp64 reference wait on the
//! checkpoint half.

use crate::modelopt::Why;
use serde_json::{Map, Value};

/// The width and group a config declares (gptq.zig:15-16).
pub const BITS: u8 = 4;
pub const GROUP: usize = 128;
/// The zero point of symmetric weights as qzeros stores it: 8 - 1, so a
/// code reads as (nibble - 8) (gptq.zig:18).
pub const ZERO_NIBBLE: u8 = 7;

/// What a `dynamic` rule does to the module its pattern matches
/// (gptq.zig:21).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Quantize,
    Skip,
}

/// One `dynamic` rule: the pattern after its `+:` or `-:`, which Python's
/// re.match anchors at the start (gptq.zig:24). Upstream's arena owns the
/// pattern; the port owns it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Rule {
    pub pattern: String,
    pub kind: Kind,
}

/// Why a GPTQ block was refused (upstream's inferred set plus JSON).
#[derive(Debug, PartialEq, Eq)]
pub enum Error {
    UnsupportedQuantization,
    Json(String),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::UnsupportedQuantization => f.write_str("UnsupportedQuantization"),
            Error::Json(e) => f.write_str(e),
        }
    }
}

impl std::error::Error for Error {}

/// A GPTQ quantization_config after admission
/// (gptq.zig:27 Config; the arena is Rust's own).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Config {
    pub rules: Vec<Rule>,
}

impl Config {
    /// The modules it quantizes: the last rule matching `module` decides,
    /// `default` where no rule does (gptq.zig:32 quantizedDefault).
    pub fn quantized_default(&self, module: &str, default: bool) -> bool {
        let mut q = default;
        for r in &self.rules {
            if regex_match(&r.pattern, module) {
                q = r.kind == Kind::Quantize;
            }
        }
        q
    }

    /// The modules it quantizes, a module no rule names included
    /// (gptq.zig:41 quantized).
    pub fn quantized(&self, module: &str) -> bool {
        self.quantized_default(module, true)
    }
}

fn object(v: Option<&Value>) -> Option<&Map<String, Value>> {
    v?.as_object()
}

fn text(v: Option<&Value>) -> Option<&str> {
    v?.as_str()
}

fn int(v: Option<&Value>) -> Option<i64> {
    v?.as_i64()
}

fn flag(v: Option<&Value>) -> Option<bool> {
    v?.as_bool()
}

fn holds(v: Option<&Value>, want: bool) -> bool {
    flag(v).unwrap_or(false) == want
}

/// The JSON kind of `v`, so a refusal of a field that is not the type it must
/// be says what it found (gptq.zig:321 kindOf).
fn kind_of(v: &Value) -> &'static str {
    match v {
        Value::Null => "null",
        Value::Bool(_) => "a bool",
        Value::Number(_) => "a number",
        Value::String(_) => "a string",
        Value::Array(_) => "an array",
        Value::Object(_) => "an object",
    }
}

/// Zig's `{?}` of an optional scalar: the value or `null`.
fn opt<T: std::fmt::Display>(v: Option<T>) -> String {
    v.map_or_else(|| "null".to_owned(), |x| x.to_string())
}

/// The GPTQ block of `config_json` admitted, else none when no
/// `quantization_config` declares `quant_method` gptq (gptq.zig:51 admit).
///
/// # Errors
/// [`Error::Json`] for unparsable input, [`Error::UnsupportedQuantization`]
/// for a field or rule outside the dialect.
pub fn admit(config_json: &str, why: &mut Why) -> Result<Option<Config>, Error> {
    let parsed: Value =
        serde_json::from_str(config_json).map_err(|e| Error::Json(e.to_string()))?;
    let Value::Object(root) = parsed else {
        return Ok(None);
    };
    config(&root, why)
}

/// `admit` over an already parsed config: the file's top-level object, whose
/// text tower is read too (gptq.zig:60 config).
///
/// # Errors
/// As [`admit`] for a gptq block.
pub fn config(root: &Map<String, Value>, why: &mut Why) -> Result<Option<Config>, Error> {
    let text_tower = object(root.get("text_config"));
    for source in [Some(root), text_tower] {
        let Some(source) = source else {
            continue;
        };
        let Some(q) = object(source.get("quantization_config")) else {
            continue;
        };
        let Some(method) = text(q.get("quant_method")) else {
            continue;
        };
        if !method.eq_ignore_ascii_case("gptq") {
            continue;
        }
        return dialect(q, why).map(Some);
    }
    Ok(None)
}

/// The fields and rules this reader reads; a value outside them is refused by
/// its field or rule name (gptq.zig:71 dialect).
fn dialect(q: &Map<String, Value>, why: &mut Why) -> Result<Config, Error> {
    let width = int(q.get("bits"));
    if width != Some(i64::from(BITS)) {
        why.set(format!(
            "quantization_config.bits: {}, expected 4",
            opt(width)
        ));
        return Err(Error::UnsupportedQuantization);
    }
    let size = int(q.get("group_size"));
    if size != Some(GROUP as i64) {
        why.set(format!(
            "quantization_config.group_size: {}, expected 128",
            opt(size)
        ));
        return Err(Error::UnsupportedQuantization);
    }
    if !holds(q.get("sym"), true) {
        why.set(format!(
            "quantization_config.sym: {}, expected true",
            opt(flag(q.get("sym")))
        ));
        return Err(Error::UnsupportedQuantization);
    }
    if let Some(v) = q.get("desc_act") {
        match v {
            Value::Bool(true) => {
                why.set("quantization_config.desc_act: true, this reader reads no act order");
                return Err(Error::UnsupportedQuantization);
            }
            Value::Bool(false) => {}
            other => {
                why.set(format!(
                    "quantization_config.desc_act: {}, expected a bool",
                    kind_of(other)
                ));
                return Err(Error::UnsupportedQuantization);
            }
        }
    }
    if let Some(v) = q.get("checkpoint_format") {
        let Some(format) = text(Some(v)) else {
            why.set(format!(
                "quantization_config.checkpoint_format: {}, expected gptq",
                kind_of(v)
            ));
            return Err(Error::UnsupportedQuantization);
        };
        if format != "gptq" {
            why.set(format!(
                "quantization_config.checkpoint_format: {format}, expected gptq"
            ));
            return Err(Error::UnsupportedQuantization);
        }
    }
    let Some(dynamic) = object(q.get("dynamic")) else {
        let found = if q.get("dynamic").is_none() {
            "absent"
        } else {
            "not an object"
        };
        why.set(format!(
            "quantization_config.dynamic: {found}, this reader reads its rules"
        ));
        return Err(Error::UnsupportedQuantization);
    };
    let mut rules = Vec::with_capacity(dynamic.len());
    for (key, value) in dynamic {
        let kind = if key.starts_with("+:") {
            Kind::Quantize
        } else if key.starts_with("-:") {
            Kind::Skip
        } else {
            why.set(format!(
                "quantization_config.dynamic {key}: no +: or -: prefix"
            ));
            return Err(Error::UnsupportedQuantization);
        };
        let pattern = &key[2..];
        if !supported(pattern) {
            why.set(format!(
                "quantization_config.dynamic {key}: outside this reader's matcher"
            ));
            return Err(Error::UnsupportedQuantization);
        }
        rule_math(value, key, why)?;
        rules.push(Rule {
            pattern: pattern.to_owned(),
            kind,
        });
    }
    let c = Config { rules };
    if !c.quantized_default("lm_head", holds(q.get("lm_head"), true)) {
        why.set(format!(
            "quantization_config.lm_head: {}, the rules do not store the head int4",
            opt(flag(q.get("lm_head")))
        ));
        return Err(Error::UnsupportedQuantization);
    }
    Ok(c)
}

/// A rule's own value: a width or group other than the admitted one is mixed
/// precision this reader does not read (gptq.zig:139 ruleMath).
fn rule_math(v: &Value, key: &str, why: &mut Why) -> Result<(), Error> {
    if v.is_null() {
        return Ok(());
    }
    let Some(o) = v.as_object() else {
        why.set(format!(
            "quantization_config.dynamic {key}: not an object of bits"
        ));
        return Err(Error::UnsupportedQuantization);
    };
    if let Some(b) = int(o.get("bits"))
        && b != i64::from(BITS)
    {
        why.set(format!(
            "quantization_config.dynamic {key}: bits {b}, expected 4"
        ));
        return Err(Error::UnsupportedQuantization);
    }
    if let Some(g) = int(o.get("group_size"))
        && g != GROUP as i64
    {
        why.set(format!(
            "quantization_config.dynamic {key}: group_size {g}, expected 128"
        ));
        return Err(Error::UnsupportedQuantization);
    }
    Ok(())
}

/// Whether a pattern uses only what [`regex_match`] reads, so a rule outside
/// the subset is refused rather than misread (gptq.zig:156 supported).
pub fn supported(pattern: &str) -> bool {
    if pattern.is_empty() {
        return false;
    }
    let bytes = pattern.as_bytes();
    let mut atom = false;
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'\\' => {
                // an escaped alphanumeric is a class or an anchor in Python's
                // re, never that character
                if i + 1 >= bytes.len() || bytes[i + 1].is_ascii_alphanumeric() {
                    return false;
                }
                i += 1;
                atom = true;
            }
            b'.' => atom = true,
            b'*' | b'+' => {
                if !atom {
                    return false;
                }
                atom = false;
            }
            b'$' => return i + 1 == bytes.len(),
            b'?' | b'[' | b']' | b'(' | b')' | b'{' | b'}' | b'|' | b'^' => return false,
            _ => atom = true,
        }
        i += 1;
    }
    true
}

/// Whether `pattern` matches the start of `module`, the subset of Python's
/// re the rules use: literals, `.`, escapes, `*`, `+` and a trailing `$`
/// (gptq.zig:182 regexMatch).
pub fn regex_match(pattern: &str, module: &str) -> bool {
    re_at(pattern.as_bytes(), 0, module.as_bytes(), 0)
}

struct Atom {
    len: usize,
    lit: Option<u8>,
}

fn re_atom(pattern: &[u8], p: usize) -> Atom {
    if pattern[p] == b'\\' && p + 1 < pattern.len() {
        return Atom {
            len: 2,
            lit: Some(pattern[p + 1]),
        };
    }
    if pattern[p] == b'.' {
        return Atom { len: 1, lit: None };
    }
    Atom {
        len: 1,
        lit: Some(pattern[p]),
    }
}

fn re_one(lit: Option<u8>, c: u8) -> bool {
    match lit {
        Some(l) => l == c,
        None => true,
    }
}

fn re_at(pattern: &[u8], p: usize, module: &[u8], t: usize) -> bool {
    if p == pattern.len() {
        return true;
    }
    if pattern[p] == b'$' && p + 1 == pattern.len() {
        return t == module.len();
    }
    let atom = re_atom(pattern, p);
    let next = p + atom.len;
    if next < pattern.len() && (pattern[next] == b'*' || pattern[next] == b'+') {
        let least = usize::from(pattern[next] == b'+');
        let mut n = 0;
        while t + n < module.len() && re_one(atom.lit, module[t + n]) {
            n += 1;
        }
        let mut k = n + 1;
        while k > least {
            k -= 1;
            if re_at(pattern, next + 1, module, t + k) {
                return true;
            }
        }
        return false;
    }
    if t < module.len() && re_one(atom.lit, module[t]) {
        return re_at(pattern, next, module, t + 1);
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream's walk (gptq_test.zig:249): the matcher reads the rule subset
    /// and anchors as Python's re.match does.
    #[test]
    fn the_matcher_reads_the_rule_subset_and_anchors_at_the_start() {
        let cases = [
            (
                ".*lm_head$",
                "language_model.lm_head",
                "language_model.lm_head.weight",
            ),
            (
                ".*\\.gate$",
                "model.language_model.layers.0.mlp.gate",
                "model.language_model.layers.0.mlp.gate_proj",
            ),
            (
                ".*linear_attn.*",
                "model.language_model.layers.0.linear_attn.in_proj_qkv",
                "model.language_model.layers.0.self_attn.q_proj",
            ),
            (
                ".*self_attn.*",
                "model.language_model.layers.3.self_attn.q_proj",
                "model.language_model.layers.3.mlp.experts.0.gate_proj",
            ),
            (
                ".*hyper_connection.*",
                "model.language_model.layers.0.attn_hyper_connection.input_mix_weight_up",
                "model.language_model.layers.0.mlp.experts.0.gate_proj",
            ),
            (
                ".*visual.*",
                "model.visual.blocks.0.attn.qkv",
                "model.language_model.embed_tokens",
            ),
            (
                ".*shared_expert.*",
                "model.language_model.layers.0.mlp.shared_expert.gate_proj",
                "model.language_model.layers.0.mlp.experts.0.gate_proj",
            ),
            (
                ".*\\.ple\\..*",
                "model.language_model.layers.0.ple.embedding",
                "model.language_model.layers.0.pleb",
            ),
            (
                ".*embed.*",
                "model.language_model.embed_tokens",
                "model.language_model.layers.0.mlp.down_proj",
            ),
            (
                ".*fc_hidden.*",
                "model.language_model.layers.0.mlp.fc_hidden.weight",
                "model.language_model.layers.0.mlp.experts.0.gate_proj",
            ),
            (
                ".*layers\\.48\\..*",
                "model.language_model.layers.48.mlp.down_proj",
                "model.language_model.layers.4.mlp.down_proj",
            ),
        ];
        for (pattern, hit, miss) in cases {
            assert!(regex_match(pattern, hit), "{pattern} on {hit}");
            assert!(!regex_match(pattern, miss), "{pattern} on {miss}");
        }
        // re.match anchors at the start, not the end
        assert!(regex_match("abc", "abcdef"));
        assert!(!regex_match("abc", "xabc"));
        assert!(regex_match("a.c", "abc"));
        assert!(!regex_match("a.c", "ac"));
        assert!(regex_match("a\\.c", "a.c"));
        assert!(!regex_match("a\\.c", "abc"));
        // '*' and '+' backtrack
        assert!(regex_match("a*b", "aaab"));
        assert!(regex_match("a*b", "b"));
        assert!(!regex_match("a*b", "aaac"));
        assert!(regex_match("a+b", "aaab"));
        assert!(!regex_match("a+b", "b"));
        assert!(regex_match("$", ""));
        assert!(!regex_match("$", "x"));
    }

    fn json_of(entries: &str) -> String {
        format!("{{\"quantization_config\": {{{entries}}}}}")
    }

    fn refuses(entries: &str, text: &str) {
        let mut why = Why::default();
        assert_eq!(
            admit(&json_of(entries), &mut why).err(),
            Some(Error::UnsupportedQuantization),
            "{entries}"
        );
        assert_eq!(why.text(), text, "{entries}");
    }

    /// Upstream's walk (gptq_test.zig:327): a config outside the dialect is
    /// refused by its field or rule name.
    #[test]
    fn a_config_outside_the_dialect_is_refused_by_its_field_or_rule_name() {
        let ok = r#""quant_method": "gptq", "bits": 4, "group_size": 128, "sym": true, "lm_head": true, "dynamic": {"+:.*lm_head$": {"bits": 4}}"#;
        let mut why = Why::default();
        admit(&json_of(ok), &mut why).unwrap().unwrap();
        refuses(
            ok.replace("\"bits\": 4,", "\"bits\": 8,").as_str(),
            "quantization_config.bits: 8, expected 4",
        );
        refuses(
            r#""quant_method": "gptq", "group_size": 128, "sym": true, "lm_head": true, "dynamic": {"+:.*lm_head$": {"bits": 4}}"#,
            "quantization_config.bits: null, expected 4",
        );
        refuses(
            r#""quant_method": "gptq", "bits": 4, "group_size": 64, "sym": true, "lm_head": true, "dynamic": {"+:.*lm_head$": {"bits": 4}}"#,
            "quantization_config.group_size: 64, expected 128",
        );
        refuses(
            r#""quant_method": "gptq", "bits": 4, "sym": true, "lm_head": true, "dynamic": {"+:.*lm_head$": {"bits": 4}}"#,
            "quantization_config.group_size: null, expected 128",
        );
        refuses(
            r#""quant_method": "gptq", "bits": 4, "group_size": 128, "sym": false, "lm_head": true, "dynamic": {"+:.*lm_head$": {"bits": 4}}"#,
            "quantization_config.sym: false, expected true",
        );
        refuses(
            r#""quant_method": "gptq", "bits": 4, "group_size": 128, "lm_head": true, "dynamic": {"+:.*lm_head$": {"bits": 4}}"#,
            "quantization_config.sym: null, expected true",
        );
        refuses(
            r#""quant_method": "gptq", "bits": 4, "group_size": 128, "sym": true, "desc_act": true, "lm_head": true, "dynamic": {"+:.*lm_head$": {"bits": 4}}"#,
            "quantization_config.desc_act: true, this reader reads no act order",
        );
        refuses(
            r#""quant_method": "gptq", "bits": 4, "group_size": 128, "sym": true, "desc_act": "false", "lm_head": true, "dynamic": {"+:.*lm_head$": {"bits": 4}}"#,
            "quantization_config.desc_act: a string, expected a bool",
        );
        refuses(
            r#""quant_method": "gptq", "bits": 4, "group_size": 128, "sym": true, "desc_act": null, "lm_head": true, "dynamic": {"+:.*lm_head$": {"bits": 4}}"#,
            "quantization_config.desc_act: null, expected a bool",
        );
        refuses(
            r#""quant_method": "gptq", "bits": 4, "group_size": 128, "sym": true, "checkpoint_format": "marlin", "lm_head": true, "dynamic": {"+:.*lm_head$": {"bits": 4}}"#,
            "quantization_config.checkpoint_format: marlin, expected gptq",
        );
        refuses(
            r#""quant_method": "gptq", "bits": 4, "group_size": 128, "sym": true, "checkpoint_format": "GPTQ", "lm_head": true, "dynamic": {"+:.*lm_head$": {"bits": 4}}"#,
            "quantization_config.checkpoint_format: GPTQ, expected gptq",
        );
        refuses(
            r#""quant_method": "gptq", "bits": 4, "group_size": 128, "sym": true, "checkpoint_format": 1, "lm_head": true, "dynamic": {"+:.*lm_head$": {"bits": 4}}"#,
            "quantization_config.checkpoint_format: a number, expected gptq",
        );
        refuses(
            r#""quant_method": "gptq", "bits": 4, "group_size": 128, "sym": true, "desc_act": false, "lm_head": false, "dynamic": {"-:.*linear_attn.*": {"bits": 4}}"#,
            "quantization_config.lm_head: false, the rules do not store the head int4",
        );
        refuses(
            r#""quant_method": "gptq", "bits": 4, "group_size": 128, "sym": true, "lm_head": true, "dynamic": {"-:.*lm_head$": {"bits": 4}}"#,
            "quantization_config.lm_head: true, the rules do not store the head int4",
        );
        refuses(
            r#""quant_method": "gptq", "bits": 4, "group_size": 128, "sym": true, "dynamic": {"-:.*linear_attn.*": {"bits": 4}}"#,
            "quantization_config.lm_head: null, the rules do not store the head int4",
        );
        refuses(
            r#""quant_method": "gptq", "bits": 4, "group_size": 128, "sym": true, "lm_head": true"#,
            "quantization_config.dynamic: absent, this reader reads its rules",
        );
        refuses(
            r#""quant_method": "gptq", "bits": 4, "group_size": 128, "sym": true, "lm_head": true, "dynamic": ["+:.*lm_head$"]"#,
            "quantization_config.dynamic: not an object, this reader reads its rules",
        );
        refuses(
            r#""quant_method": "gptq", "bits": 4, "group_size": 128, "sym": true, "lm_head": true, "dynamic": {"lm_head": {"bits": 4}}"#,
            "quantization_config.dynamic lm_head: no +: or -: prefix",
        );
        refuses(
            r#""quant_method": "gptq", "bits": 4, "group_size": 128, "sym": true, "lm_head": true, "dynamic": {"+:.*lm_head$": {"bits": 4}, "-:.*linear_attn(.*": {"bits": 4}}"#,
            "quantization_config.dynamic -:.*linear_attn(.*: outside this reader's matcher",
        );
        refuses(
            r#""quant_method": "gptq", "bits": 4, "group_size": 128, "sym": true, "lm_head": true, "dynamic": {"+:.*lm_head$": {"bits": 4}, "-:^model.*": {"bits": 4}}"#,
            "quantization_config.dynamic -:^model.*: outside this reader's matcher",
        );
        refuses(
            r#""quant_method": "gptq", "bits": 4, "group_size": 128, "sym": true, "lm_head": true, "dynamic": {"+:.*lm_head$": {"bits": 4}, "-:a**": {"bits": 4}}"#,
            "quantization_config.dynamic -:a**: outside this reader's matcher",
        );
        refuses(
            r#""quant_method": "gptq", "bits": 4, "group_size": 128, "sym": true, "lm_head": true, "dynamic": {"+:.*lm_head$": {"bits": 4}, "-:a$b": {"bits": 4}}"#,
            "quantization_config.dynamic -:a$b: outside this reader's matcher",
        );
        refuses(
            r#""quant_method": "gptq", "bits": 4, "group_size": 128, "sym": true, "lm_head": true, "dynamic": {"+:.*lm_head$": {"bits": 4}, "-:": {"bits": 4}}"#,
            "quantization_config.dynamic -:: outside this reader's matcher",
        );
        refuses(
            r#""quant_method": "gptq", "bits": 4, "group_size": 128, "sym": true, "lm_head": true, "dynamic": {"+:.*lm_head$": {"bits": 8}}"#,
            "quantization_config.dynamic +:.*lm_head$: bits 8, expected 4",
        );
        refuses(
            r#""quant_method": "gptq", "bits": 4, "group_size": 128, "sym": true, "lm_head": true, "dynamic": {"+:.*lm_head$": {"bits": 4, "group_size": 64}}"#,
            "quantization_config.dynamic +:.*lm_head$: group_size 64, expected 128",
        );
        refuses(
            r#""quant_method": "gptq", "bits": 4, "group_size": 128, "sym": true, "lm_head": true, "dynamic": {"+:.*lm_head$": 4}"#,
            "quantization_config.dynamic +:.*lm_head$: not an object of bits",
        );
    }

    /// Upstream's walk (gptq_test.zig:411): no gptq block is not this
    /// reader's, the head rule may stand alone, and the method's case
    /// does not matter.
    #[test]
    fn no_gptq_block_is_not_this_readers_and_the_head_rule_may_stand_alone() {
        let mut why = Why::default();
        for json in [
            "{}",
            r#"{"quantization": {"group_size": 32, "bits": 4}}"#,
            r#"{"quantization_config": {"quant_method": "modelopt", "quant_algo": "NVFP4"}}"#,
            r#"{"quantization_config": {"quant_method": "exl3"}}"#,
            "[1]",
        ] {
            assert_eq!(admit(json, &mut why).unwrap(), None, "{json}");
        }
        // the head is quantized by its rule alone, as the export may leave
        // lm_head out of the config
        let forced = admit(
            r#"{"quantization_config": {"quant_method": "gptq", "bits": 4, "group_size": 128, "sym": true, "lm_head": false, "dynamic": {"+:.*lm_head$": null}}}"#,
            &mut why,
        )
        .unwrap()
        .unwrap();
        assert!(forced.quantized("language_model.lm_head"));
        // a rule set with no exclusions quantizes whatever it is asked about
        let all = admit(
            r#"{"text_config": {"quantization_config": {"quant_method": "gptq", "bits": 4, "group_size": 128, "sym": true, "lm_head": true, "dynamic": {}}}}"#,
            &mut why,
        )
        .unwrap()
        .unwrap();
        assert_eq!(all.rules.len(), 0);
        assert!(all.quantized("model.language_model.layers.0.linear_attn.in_proj_qkv"));
        // GPTQ spelled in another case is the same method
        admit(
            &json_of(r#""quant_method": "GPTQ", "bits": 4, "group_size": 128, "sym": true, "lm_head": true, "dynamic": {"+:.*lm_head$": {"bits": 4}}"#),
            &mut why,
        )
        .unwrap()
        .unwrap();
    }

    /// Upstream's walk (gptq_test.zig:449): the last rule matching a module
    /// decides, and no rule leaves it quantized.
    #[test]
    fn the_last_rule_matching_a_module_decides() {
        let mut why = Why::default();
        let cfg = admit(
            r#"{"quantization_config": {"quant_method": "gptq", "bits": 4, "group_size": 128, "sym": true, "lm_head": true, "dynamic": {"-:.*experts.*": {"bits": 4}, "+:.*gate_proj$": {"bits": 4}}}}"#,
            &mut why,
        )
        .unwrap()
        .unwrap();
        assert!(!cfg.quantized("m.experts.0.down_proj"));
        assert!(cfg.quantized("m.experts.0.gate_proj"));
        let other = admit(
            r#"{"quantization_config": {"quant_method": "gptq", "bits": 4, "group_size": 128, "sym": true, "lm_head": true, "dynamic": {"+:.*gate_proj$": {"bits": 4}, "-:.*experts.*": {"bits": 4}}}}"#,
            &mut why,
        )
        .unwrap()
        .unwrap();
        assert!(!other.quantized("m.experts.0.gate_proj"));
        assert!(!other.quantized("m.experts.0.up_proj"));
        assert!(other.quantized("m.layers.0.mlp.gate_proj"));
    }
}
