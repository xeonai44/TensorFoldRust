//! AutoGPTQ v1 weights: the dialect's constants, its rules and the rule
//! matcher.
//!
//! Port of `zig/src/core/quant/gptq.zig` (349 lines): the constants,
//! `Kind`/`Rule`, the config admission, the stored tensors with their fp64
//! reference, and the Python-`re.match`-shaped matcher.

use crate::checkpoint::Checkpoint;
use crate::modelopt::Why;
use serde_json::{Map, Value};
use tensorfold_safetensors::{DType, Tensor};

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

/// Why a stored module was refused (gptq.zig's set over the checkpoint's).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReadError {
    MissingTensor,
    UnexpectedTensor,
    UnsupportedQuantization,
}

impl std::fmt::Display for ReadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            ReadError::MissingTensor => "MissingTensor",
            ReadError::UnexpectedTensor => "UnexpectedTensor",
            ReadError::UnsupportedQuantization => "UnsupportedQuantization",
        })
    }
}

impl std::error::Error for ReadError {}

/// One module as stored: qweight int32 [k / 8, n], scales f16 [k / 128, n],
/// qzeros int32 [k / 128, n / 8] (gptq.zig:219 Host; the views live as long as
/// the checkpoint).
pub struct Host<'a> {
    pub qweight: Tensor<'a>,
    pub scales: Tensor<'a>,
    pub qzeros: Tensor<'a>,
    pub n: usize,
    pub k: usize,
}

/// `module`'s tensors from `ck`, each refusal logged
/// (gptq.zig:222 read).
///
/// # Errors
/// As [`read_why`].
pub fn read<'a>(
    ck: &'a Checkpoint,
    module: &str,
    n: usize,
    k: usize,
) -> Result<Host<'a>, ReadError> {
    let mut why = Why::default();
    read_why(ck, module, n, k, &mut why).inspect_err(|_| {
        if !why.text().is_empty() {
            eprintln!("{}", why.text());
        }
    })
}

/// `read`, the refusal kept in `why` instead of the log
/// (gptq.zig:231 readWhy).
///
/// # Errors
/// [`ReadError::UnexpectedTensor`] for a shape that is not 4-bit groups of
/// 128 in words of 8 codes, a malformed tensor, or an act-order table;
/// [`ReadError::MissingTensor`] for an absent one;
/// [`ReadError::UnsupportedQuantization`] for a non-symmetric zero point.
pub fn read_why<'a>(
    ck: &'a Checkpoint,
    module: &str,
    n: usize,
    k: usize,
    why: &mut Why,
) -> Result<Host<'a>, ReadError> {
    if n == 0 || k == 0 || n % 8 != 0 || k % GROUP != 0 {
        why.set(format!(
            "{module}: [n, k] of [{n}, {k}] is not 4-bit groups of 128 in words of 8 codes"
        ));
        return Err(ReadError::UnexpectedTensor);
    }
    let qweight = fetch(ck, module, "qweight", DType::I32, &[k / 8, n], why)?;
    let scales = fetch(ck, module, "scales", DType::F16, &[k / GROUP, n], why)?;
    let qzeros = fetch(ck, module, "qzeros", DType::I32, &[k / GROUP, n / 8], why)?;
    if let Some(at) = zeros_off(qzeros.data) {
        why.set(format!(
            "{module}.qzeros: byte {at} is 0x{:02x}, a symmetric weight's every nibble is 7",
            qzeros.data[at]
        ));
        return Err(ReadError::UnsupportedQuantization);
    }
    let gidx = format!("{module}.g_idx");
    if ck.contains(&gidx) {
        let g = ck.get(&gidx).map_err(|_| ReadError::MissingTensor)?;
        if g.shape.iter().product::<usize>() != 0 {
            why.set(format!(
                "{module}.g_idx: {} {}, act order is not read",
                dtype_text(g.dtype),
                shape_text(g.shape)
            ));
            return Err(ReadError::UnexpectedTensor);
        }
    }
    Ok(Host {
        qweight,
        scales,
        qzeros,
        n,
        k,
    })
}

/// A dtype as upstream's `{t}` prints it (the lowercase enum tag).
fn dtype_text(dtype: DType) -> &'static str {
    match dtype {
        DType::Bool => "bool",
        DType::U8 => "u8",
        DType::I8 => "i8",
        DType::U16 => "u16",
        DType::I16 => "i16",
        DType::F16 => "f16",
        DType::BF16 => "bf16",
        DType::U32 => "u32",
        DType::I32 => "i32",
        DType::F32 => "f32",
        DType::U64 => "u64",
        DType::I64 => "i64",
        DType::F64 => "f64",
        DType::F8E4M3 => "f8_e4m3",
        DType::F8E5M2 => "f8_e5m2",
        DType::F8E8M0 => "f8_e8m0",
    }
}

/// A shape as upstream's `{any}` prints it: `{ 32, 8 }` (gptq.zig's why text).
fn shape_text(shape: &[usize]) -> String {
    let dims: Vec<String> = shape.iter().map(usize::to_string).collect();
    format!("{{ {} }}", dims.join(", "))
}

/// `{module}.{tail}` of `dtype` and `shape`, its bytes whole; a missing
/// tensor refused by name (gptq.zig:256 fetch).
fn fetch<'a>(
    ck: &'a Checkpoint,
    module: &str,
    tail: &str,
    dtype: DType,
    shape: &[usize],
    why: &mut Why,
) -> Result<Tensor<'a>, ReadError> {
    let name = format!("{module}.{tail}");
    let Ok(t) = ck.get(&name) else {
        why.set(format!("{module}: no {tail}, a GPTQ weight stores it"));
        return Err(ReadError::MissingTensor);
    };
    let need: usize = shape.iter().product();
    if t.is(dtype, shape) {
        if need * dtype.size() == t.data.len() {
            return Ok(t);
        }
        why.set(format!(
            "{name}: {} bytes, {} {} needs {}",
            t.data.len(),
            dtype_text(dtype),
            shape_text(shape),
            need * dtype.size()
        ));
        return Err(ReadError::UnexpectedTensor);
    }
    why.set(format!(
        "{name}: {} {}, expected {} {}",
        dtype_text(t.dtype),
        shape_text(t.shape),
        dtype_text(dtype),
        shape_text(shape)
    ));
    Err(ReadError::UnexpectedTensor)
}

/// The first qzeros byte whose two nibbles are not both the zero nibble,
/// else none (gptq.zig:313 zerosOff).
pub fn zeros_off(qzeros: &[u8]) -> Option<usize> {
    let all: u8 = ZERO_NIBBLE << 4 | ZERO_NIBBLE;
    qzeros.iter().position(|b| *b != all)
}

/// Weights of a module: its columns by its inputs (gptq.zig:276 elements).
pub fn elements(h: &Host<'_>) -> usize {
    h.n * h.k
}

/// The code of input `k` in column `n`: nibble `k % 8` of the word at
/// [k / 8, n] (gptq.zig:286 code).
pub fn code(h: &Host<'_>, n: usize, k: usize) -> u8 {
    assert!(n < h.n && k < h.k);
    let at = ((k / 8) * h.n + n) * 4;
    let w = u32::from_le_bytes(h.qweight.data[at..][..4].try_into().expect("4 bytes"));
    ((w >> (4 * (k % 8))) & 0xF) as u8
}

/// The fp16 scale of the group holding input `k` in column `n`, widened
/// exactly (gptq.zig:294 scale).
pub fn scale(h: &Host<'_>, n: usize, k: usize) -> f64 {
    assert!(n < h.n && k < h.k);
    let at = ((k / GROUP) * h.n + n) * 2;
    let half = u16::from_le_bytes(h.scales.data[at..][..2].try_into().expect("2 bytes"));
    crate::exl3_format::f64_of_f16_bits(half)
}

/// The dequantized weight of input `k` in column `n`: (code - 8) * scale,
/// exact in binary64 (gptq.zig:281 weight).
pub fn weight(h: &Host<'_>, n: usize, k: usize) -> f64 {
    (i32::from(code(h, n, k)) - 8) as f64 * scale(h, n, k)
}

/// The stored tensors hold exactly what `Host`'s [n, k] says
/// (gptq.zig:307 sized).
fn sized(h: &Host<'_>) -> bool {
    if h.n == 0 || h.k == 0 || h.n % 8 != 0 || h.k % GROUP != 0 {
        return false;
    }
    let words = h.k / 8 * h.n;
    if !h.qweight.is(DType::I32, &[h.k / 8, h.n]) || h.qweight.data.len() != words * 4 {
        return false;
    }
    let scales = h.k / GROUP * h.n;
    if !h.scales.is(DType::F16, &[h.k / GROUP, h.n]) || h.scales.data.len() != scales * 2 {
        return false;
    }
    h.qzeros.is(DType::I32, &[h.k / GROUP, h.n / 8]) && h.qzeros.data.len() == scales / 8 * 4
}

/// Every weight, row-major [n, k], into `out` (gptq.zig:301 reference).
///
/// # Errors
/// `UnexpectedTensor` for a malformed store or a wrong output length.
pub fn reference(h: &Host<'_>, out: &mut [f64]) -> Result<(), ReadError> {
    if !sized(h) || out.len() != elements(h) {
        return Err(ReadError::UnexpectedTensor);
    }
    for n in 0..h.n {
        for k in 0..h.k {
            out[n * h.k + k] = weight(h, n, k);
        }
    }
    Ok(())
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
    use crate::checkpoint_fixture::{self, Entry};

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
        assert!(regex_match(".*\\.48\\..*", "layers.48.x"));
        assert!(!regex_match(".*\\.48\\..*", "layers.480.x"));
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

    /// The stored module over a synthetic checkpoint: read, code, scale,
    /// weight and the fp64 reference, plus the refusals gptq names
    /// (gptq_test.zig's tensor walks).
    #[test]
    fn a_stored_module_reads_and_references_its_weights() {
        use crate::checkpoint_fixture::Entry;
        let n = 8usize;
        let k = 128usize;
        let qweight: Vec<u8> = (0..(k / 8) * n * 4).map(|i| (i % 251) as u8).collect();
        let scales: Vec<u8> = std::iter::repeat_n(0x3C00u16.to_le_bytes(), (k / 128) * n)
            .flatten()
            .collect();
        let qzeros: Vec<u8> = std::iter::repeat_n(0x77777777u32, (k / 128) * (n / 8))
            .flat_map(u32::to_le_bytes)
            .collect();
        let dir = std::env::temp_dir().join(format!("fz-gptq-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let entries = [
            Entry {
                name: "m.qweight",
                dtype: "I32",
                shape: &[k / 8, n],
                bytes: &qweight,
            },
            Entry {
                name: "m.scales",
                dtype: "F16",
                shape: &[k / 128, n],
                bytes: &scales,
            },
            Entry {
                name: "m.qzeros",
                dtype: "I32",
                shape: &[k / 128, n / 8],
                bytes: &qzeros,
            },
        ];
        crate::checkpoint_fixture::write(&dir.join("model.safetensors"), &entries).unwrap();
        let ck = Checkpoint::open(&dir).unwrap();
        let h = read(&ck, "m", n, k).unwrap();
        assert_eq!(elements(&h), n * k);
        let w0 = u32::from_le_bytes(qweight[0..4].try_into().unwrap());
        assert_eq!(code(&h, 0, 0), (w0 & 0xF) as u8);
        assert_eq!(scale(&h, 0, 0), 1.0);
        assert_eq!(weight(&h, 0, 0), f64::from((w0 & 0xF) as i32 - 8));
        let mut out = vec![0f64; n * k];
        reference(&h, &mut out).unwrap();
        assert_eq!(out[0], weight(&h, 0, 0));
        assert_eq!(out[n * k - 1], weight(&h, n - 1, k - 1));
        // the refusals: a bad [n, k], a missing module, a non-symmetric zero point
        let mut why = Why::default();
        assert_eq!(
            read_why(&ck, "m", 7, k, &mut why).err(),
            Some(ReadError::UnexpectedTensor)
        );
        assert_eq!(
            read_why(&ck, "missing", n, k, &mut why).err(),
            Some(ReadError::MissingTensor)
        );
        assert!(why.text().contains("no qweight"));
        assert_eq!(zeros_off(&[0x77, 0x70]), Some(1));
        assert_eq!(zeros_off(&[0x77, 0x77]), None);
        std::fs::remove_dir_all(&dir).ok();
    }

    /// Upstream: `gptq_test.zig:12  const config_json = @embedFile(...)`.
    const CONFIG_JSON: &str = include_str!("../../fixtures/gptq_synth/config.json");
    const EXPERT: &str = "model.language_model.layers.0.mlp.experts.0.gate_proj";
    const HEAD: &str = "language_model.lm_head";

    /// The fp16 bit patterns the fixture stores (gptq_test.zig:19).
    const SCALE_BITS: [[u16; 8]; 2] = [
        [
            0x3C00, 0x3555, 0xB800, 0x0011, 0x4900, 0x7BFF, 0x8000, 0x3E00,
        ],
        [
            0x4200, 0xBC00, 0x5000, 0x3400, 0x0001, 0x3800, 0xC000, 0x3900,
        ],
    ];

    /// A full 0..15 cycle per column, a third of a turn apart (gptq_test.zig:25).
    fn code_of(c: usize, k: usize) -> u8 {
        ((k + 3 * c) % 16) as u8
    }

    /// What those codes and scale bits mean by the format's definition
    /// (gptq_test.zig:29).
    fn want(c: usize, k: usize) -> f64 {
        let half = crate::exl3_format::f64_of_f16_bits(SCALE_BITS[k / GROUP][c]);
        (i32::from(code_of(c, k)) - 8) as f64 * half
    }

    /// AutoGPTQ v1's qweight packing (gptq_test.zig:35).
    fn pack(k: usize, n: usize) -> Vec<u8> {
        let mut out = vec![0u8; (k / 8) * n * 4];
        for w in 0..k / 8 {
            for c in 0..n {
                for j in 0..8 {
                    let q = code_of(c, w * 8 + j);
                    out[(w * n + c) * 4 + j / 2] |= if j % 2 == 0 { q } else { q << 4 };
                }
            }
        }
        out
    }

    fn scales(k: usize, n: usize) -> Vec<u8> {
        let mut out = vec![0u8; (k / GROUP) * n * 2];
        for g in 0..k / GROUP {
            for c in 0..n {
                out[(g * n + c) * 2..][..2].copy_from_slice(&SCALE_BITS[g][c].to_le_bytes());
            }
        }
        out
    }

    fn zeros(k: usize, n: usize) -> Vec<u8> {
        vec![0x77u8; (k / GROUP) * (n / 8) * 4]
    }

    /// The synthetic checkpoint's six tensors (gptq_test.zig:55 Synth).
    struct Synth {
        bytes: Vec<Vec<u8>>,
        shapes: Vec<[usize; 2]>,
        names: Vec<String>,
        dtypes: Vec<&'static str>,
    }

    impl Synth {
        fn new() -> Synth {
            const MODULES: [&str; 2] = [EXPERT, HEAD];
            const NS: [usize; 2] = [8, 8];
            const KS: [usize; 2] = [256, 128];
            const TAILS: [&str; 3] = ["qweight", "scales", "qzeros"];
            const DTYPES: [&str; 3] = ["I32", "F16", "I32"];
            let mut s = Synth {
                bytes: Vec::with_capacity(6),
                shapes: Vec::with_capacity(6),
                names: Vec::with_capacity(6),
                dtypes: Vec::with_capacity(6),
            };
            for m in 0..2 {
                let n = NS[m];
                let k = KS[m];
                for t in 0..3 {
                    let bytes = match t {
                        0 => pack(k, n),
                        1 => scales(k, n),
                        _ => zeros(k, n),
                    };
                    let shape = match t {
                        0 => [k / 8, n],
                        1 => [k / GROUP, n],
                        _ => [k / GROUP, n / 8],
                    };
                    s.bytes.push(bytes);
                    s.shapes.push(shape);
                    s.names.push(format!("{}.{}", MODULES[m], TAILS[t]));
                    s.dtypes.push(DTYPES[t]);
                }
            }
            s
        }

        fn entries(&self) -> Vec<Entry<'_>> {
            (0..6)
                .map(|i| Entry {
                    name: &self.names[i],
                    dtype: self.dtypes[i],
                    shape: &self.shapes[i],
                    bytes: &self.bytes[i],
                })
                .collect()
        }
    }

    /// A checkpoint folder: `config.json` and one `model.safetensors`
    /// (gptq_test.zig:90 Folder). The checkpoint drops before the directory
    /// guard removes the folder.
    struct Dir(std::path::PathBuf);

    impl Drop for Dir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    struct Folder {
        ck: Checkpoint,
        dir: Dir,
    }

    impl Folder {
        fn open(entries: &[Entry<'_>]) -> Folder {
            use std::sync::atomic::{AtomicU64, Ordering};
            static NEXT: AtomicU64 = AtomicU64::new(0);
            let path = std::env::temp_dir().join(format!(
                "tf-gptq-synth-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ));
            let _ = std::fs::remove_dir_all(&path);
            std::fs::create_dir_all(&path).unwrap();
            std::fs::write(path.join("config.json"), CONFIG_JSON).unwrap();
            checkpoint_fixture::write(&path.join("model.safetensors"), entries).unwrap();
            let ck = Checkpoint::open(&path).unwrap();
            Folder { ck, dir: Dir(path) }
        }
    }

    /// `entries` read as `module` [n, k] fail with `err`, the refusal saying
    /// exactly `text` (gptq_test.zig:511 refusedTensor).
    fn refused_tensor(
        entries: &[Entry<'_>],
        module: &str,
        n: usize,
        k: usize,
        err: ReadError,
        text: &str,
    ) {
        let f = Folder::open(entries);
        let mut why = Why::default();
        assert_eq!(read_why(&f.ck, module, n, k, &mut why).err(), Some(err));
        assert_eq!(text, why.text());
    }

    /// `entries` with tensor `i` replaced by `e`, or by an unrelated tensor
    /// when `e` is none (gptq_test.zig:523 edited).
    fn edited<'a>(
        base: &[Entry<'a>],
        i: usize,
        e: Option<Entry<'a>>,
        unrelated: Entry<'a>,
    ) -> Vec<Entry<'a>> {
        let mut out = base.to_vec();
        out[i] = e.unwrap_or(unrelated);
        out
    }

    const ONE_SHAPE: [usize; 1] = [1];
    const ONE_BYTE: [u8; 1] = [0];

    fn unrelated<'a>() -> Entry<'a> {
        Entry {
            name: "x.unrelated",
            dtype: "U8",
            shape: &ONE_SHAPE,
            bytes: &ONE_BYTE,
        }
    }

    /// Upstream: `gptq_test.zig:135  test "gptq: the synthetic checkpoint's
    /// config is admitted and names the modules it stores quantized"`.
    #[test]
    fn the_synthetic_checkpoints_config_is_admitted_and_names_the_modules_it_stores_quantized() {
        let s = Synth::new();
        let entries = s.entries();
        let f = Folder::open(&entries);
        let json = std::fs::read_to_string(f.dir.0.join("config.json")).unwrap();
        let mut why = Why::default();
        let cfg = admit(&json, &mut why).unwrap().unwrap();
        assert_eq!(cfg.rules.len(), 11);
        assert_eq!(why.text(), "");
        for m in [
            EXPERT,
            "model.language_model.layers.47.mlp.experts.511.down_proj",
            "model.language_model.layers.3.mlp.experts.0.up_proj",
            "language_model.lm_head",
        ] {
            assert!(cfg.quantized(m), "{m}");
        }
        for m in [
            "model.language_model.layers.0.linear_attn.in_proj_qkv",
            "model.language_model.layers.3.self_attn.q_proj",
            "model.language_model.layers.0.attn_hyper_connection.input_mix_weight_up",
            "model.visual.blocks.0.attn.qkv",
            "model.language_model.layers.0.mlp.shared_expert.gate_proj",
            "model.language_model.layers.0.ple.embedding",
            "model.language_model.embed_tokens",
            "model.language_model.layers.0.mlp.fc_hidden",
            "model.language_model.layers.48.mlp.down_proj",
            "model.language_model.layers.0.mlp.gate",
        ] {
            assert!(!cfg.quantized(m), "{m}");
        }
    }

    /// Upstream: `gptq_test.zig:169  test "gptq: the stored tensors
    /// dequantize to the binary64 fixture"`.
    #[test]
    fn the_stored_tensors_dequantize_to_the_binary64_fixture() {
        let s = Synth::new();
        let entries = s.entries();
        let f = Folder::open(&entries);
        let h = read(&f.ck, EXPERT, 8, 256).unwrap();
        assert_eq!(elements(&h), 8 * 256);
        let mut got = [0f64; 8 * 256];
        reference(&h, &mut got).unwrap();
        for c in 0..8 {
            for k in 0..256 {
                let bits = got[c * 256 + k].to_bits();
                assert_eq!(bits, want(c, k).to_bits(), "column {c} input {k}");
            }
        }
        // the binary64 fixture: every code, both groups, a negative, a
        // subnormal and a negative zero
        let spot: [(usize, usize, f64); 44] = [
            (0, 0, -8.0),
            (0, 1, -7.0),
            (0, 2, -6.0),
            (0, 3, -5.0),
            (0, 4, -4.0),
            (0, 5, -3.0),
            (0, 6, -2.0),
            (0, 7, -1.0),
            (0, 8, 0.0),
            (0, 9, 1.0),
            (0, 10, 2.0),
            (0, 11, 3.0),
            (0, 12, 4.0),
            (0, 13, 5.0),
            (0, 14, 6.0),
            (0, 15, 7.0),
            (1, 0, -1.666259765625),
            (1, 1, -1.3330078125),
            (1, 2, -0.999755859375),
            (1, 3, -0.66650390625),
            (1, 4, -0.333251953125),
            (1, 5, 0.0),
            (1, 6, 0.333251953125),
            (1, 7, 0.66650390625),
            (2, 0, 1.0),
            (2, 1, 0.5),
            (2, 2, -0.0),
            (2, 3, -0.5),
            (3, 0, 1.0132789611816406e-06),
            (3, 1, 2.0265579223632812e-06),
            (0, 128, -24.0),
            (0, 129, -21.0),
            (0, 130, -18.0),
            (0, 131, -15.0),
            (0, 132, -12.0),
            (0, 133, -9.0),
            (0, 134, -6.0),
            (0, 135, -3.0),
            (7, 128, -1.875),
            (7, 129, -1.25),
            (7, 130, -0.625),
            (7, 131, 0.0),
            (4, 128, 2.384185791015625e-07),
            (4, 129, 2.980232238769531e-07),
        ];
        // the remaining two spot entries: negative-zero scale turns a
        // negative code positive
        let more = [(6usize, 0usize, 0.0f64), (6, 1, 0.0)];
        for (c, k, w) in spot.into_iter().chain(more) {
            assert_eq!(w.to_bits(), got[c * 256 + k].to_bits(), "spot c {c} k {k}");
        }
        assert_eq!(code(&h, 0, 15), 15);
        assert_eq!(code(&h, 2, 2), 8); // the zero point itself
        assert_eq!(scale(&h, 1, 100), 0.333251953125);
        assert_eq!(scale(&h, 0, 128), 3.0);
        assert_eq!(weight(&h, 0, 10).to_bits(), 2.0f64.to_bits());
        let hd = read(&f.ck, HEAD, 8, 128).unwrap();
        let mut one = [0f64; 8 * 128];
        reference(&hd, &mut one).unwrap();
        assert_eq!(one[0].to_bits(), (-8.0f64).to_bits());
        assert_eq!(got[128].to_bits(), (-24.0f64).to_bits());
    }

    /// Upstream: `gptq_test.zig:284  test "gptq: an escape of an alphanumeric
    /// character is refused, as Python's re reads it as a class or an anchor"`.
    #[test]
    fn an_escape_of_an_alphanumeric_character_is_refused() {
        refuses(
            r#""quant_method": "gptq", "bits": 4, "group_size": 128, "sym": true, "desc_act": false, "lm_head": true, "dynamic": {"+:.*lm_head$": {"bits": 4}, "-:.*layers\\.\\d+\\.mlp.*": {"bits": 4}}"#,
            r"quantization_config.dynamic -:.*layers\.\d+\.mlp.*: outside this reader's matcher",
        );
        refuses(
            r#""quant_method": "gptq", "bits": 4, "group_size": 128, "sym": true, "desc_act": false, "lm_head": true, "dynamic": {"+:.*lm_head$": {"bits": 4}, "-:.*\\w+.*": {"bits": 4}}"#,
            r"quantization_config.dynamic -:.*\w+.*: outside this reader's matcher",
        );
        refuses(
            r#""quant_method": "gptq", "bits": 4, "group_size": 128, "sym": true, "desc_act": false, "lm_head": true, "dynamic": {"+:.*lm_head$": {"bits": 4}, "-:.*\\s+\\b.*": {"bits": 4}}"#,
            r"quantization_config.dynamic -:.*\s+\b.*: outside this reader's matcher",
        );
        // an escape of a non-alphanumeric character is the character itself,
        // in Python's re and in this matcher
        assert!(regex_match(r"a\+b", "a+b"));
        assert!(!regex_match(r"a\+b", "aab"));
        assert!(regex_match(r"a\$", "a$"));
        assert!(regex_match(r"a\\b", r"a\b"));
        let mut why = Why::default();
        let plus = admit(
            &json_of(
                r#""quant_method": "gptq", "bits": 4, "group_size": 128, "sym": true, "desc_act": false, "lm_head": true, "dynamic": {"+:.*lm_head$": {"bits": 4}, "-:a\\+b.*": {"bits": 4}}"#,
            ),
            &mut why,
        )
        .unwrap()
        .unwrap();
        assert!(!plus.quantized("a+bzzz"));
        assert!(plus.quantized("aab"));
    }

    /// Upstream: `gptq_test.zig:489  test "gptq: every tensor it refuses is
    /// named, the zero point and act order included"`.
    #[test]
    fn every_tensor_it_refuses_is_named_the_zero_point_and_act_order_included() {
        let s = Synth::new();
        let entries = s.entries();
        let f = Folder::open(&entries);
        let _ = read(&f.ck, EXPERT, 8, 256).unwrap();
        let _ = read(&f.ck, HEAD, 8, 128).unwrap();
        let e = ReadError::UnexpectedTensor;
        let q = ReadError::UnsupportedQuantization;
        let m = ReadError::MissingTensor;
        refused_tensor(
            &entries,
            EXPERT,
            5,
            256,
            e,
            &format!("{EXPERT}: [n, k] of [5, 256] is not 4-bit groups of 128 in words of 8 codes"),
        );
        refused_tensor(
            &entries,
            EXPERT,
            8,
            192,
            e,
            &format!("{EXPERT}: [n, k] of [8, 192] is not 4-bit groups of 128 in words of 8 codes"),
        );
        refused_tensor(
            &entries,
            EXPERT,
            8,
            128,
            e,
            &format!("{EXPERT}.qweight: i32 {{ 32, 8 }}, expected i32 {{ 16, 8 }}"),
        );
        let wide = [16usize, 16];
        let qw_wide = Entry {
            name: entries[0].name,
            dtype: "I32",
            shape: &wide,
            bytes: &s.bytes[0],
        };
        refused_tensor(
            &edited(&entries, 0, Some(qw_wide), unrelated()),
            EXPERT,
            8,
            256,
            e,
            &format!("{EXPERT}.qweight: i32 {{ 16, 16 }}, expected i32 {{ 32, 8 }}"),
        );
        let qw_u8 = Entry {
            name: entries[0].name,
            dtype: "U8",
            shape: &s.shapes[0],
            bytes: &s.bytes[0][..256],
        };
        refused_tensor(
            &edited(&entries, 0, Some(qw_u8), unrelated()),
            EXPERT,
            8,
            256,
            e,
            &format!("{EXPERT}.qweight: u8 {{ 32, 8 }}, expected i32 {{ 32, 8 }}"),
        );
        let f32_scales = [0u8; 64];
        let sc_f32 = Entry {
            name: entries[1].name,
            dtype: "F32",
            shape: &s.shapes[1],
            bytes: &f32_scales,
        };
        refused_tensor(
            &edited(&entries, 1, Some(sc_f32), unrelated()),
            EXPERT,
            8,
            256,
            e,
            &format!("{EXPERT}.scales: f32 {{ 2, 8 }}, expected f16 {{ 2, 8 }}"),
        );
        let sc_bf16 = Entry {
            name: entries[1].name,
            dtype: "BF16",
            shape: &s.shapes[1],
            bytes: &s.bytes[1],
        };
        refused_tensor(
            &edited(&entries, 1, Some(sc_bf16), unrelated()),
            EXPERT,
            8,
            256,
            e,
            &format!("{EXPERT}.scales: bf16 {{ 2, 8 }}, expected f16 {{ 2, 8 }}"),
        );
        let flipped = [8usize, 2];
        let sc_flipped = Entry {
            name: entries[1].name,
            dtype: "F16",
            shape: &flipped,
            bytes: &s.bytes[1],
        };
        refused_tensor(
            &edited(&entries, 1, Some(sc_flipped), unrelated()),
            EXPERT,
            8,
            256,
            e,
            &format!("{EXPERT}.scales: f16 {{ 8, 2 }}, expected f16 {{ 2, 8 }}"),
        );
        let half = [2usize, 2];
        let wide_zeroes = [0u8; 16];
        let qz_wide = Entry {
            name: entries[2].name,
            dtype: "I32",
            shape: &half,
            bytes: &wide_zeroes,
        };
        refused_tensor(
            &edited(&entries, 2, Some(qz_wide), unrelated()),
            EXPERT,
            8,
            256,
            e,
            &format!("{EXPERT}.qzeros: i32 {{ 2, 2 }}, expected i32 {{ 2, 1 }}"),
        );
        let mut bad = s.bytes[5].clone();
        bad[3] = 0x87;
        refused_tensor(
            &edited(
                &entries,
                5,
                Some(Entry {
                    name: entries[5].name,
                    dtype: "I32",
                    shape: &s.shapes[5],
                    bytes: &bad,
                }),
                unrelated(),
            ),
            HEAD,
            8,
            128,
            q,
            &format!("{HEAD}.qzeros: byte 3 is 0x87, a symmetric weight's every nibble is 7"),
        );
        bad[3] = 0x78;
        refused_tensor(
            &edited(
                &entries,
                5,
                Some(Entry {
                    name: entries[5].name,
                    dtype: "I32",
                    shape: &s.shapes[5],
                    bytes: &bad,
                }),
                unrelated(),
            ),
            HEAD,
            8,
            128,
            q,
            &format!("{HEAD}.qzeros: byte 3 is 0x78, a symmetric weight's every nibble is 7"),
        );
        bad[3] = 0x77;
        bad[0] = 0x00;
        refused_tensor(
            &edited(
                &entries,
                5,
                Some(Entry {
                    name: entries[5].name,
                    dtype: "I32",
                    shape: &s.shapes[5],
                    bytes: &bad,
                }),
                unrelated(),
            ),
            HEAD,
            8,
            128,
            q,
            &format!("{HEAD}.qzeros: byte 0 is 0x00, a symmetric weight's every nibble is 7"),
        );
        // a store that hands back fewer bytes than its header declares
        // (checkpoint_direct's copies) is refused by name
        let mut copies = crate::checkpoint::Copies::new();
        copies.insert(
            entries[0].name.to_string(),
            crate::checkpoint::CopiedSlice::from_slice(&s.bytes[0][..1020]),
        );
        let short = Folder::open(&entries);
        short.ck.set_copies(Some(std::sync::Arc::new(copies)));
        let mut why = Why::default();
        assert_eq!(read_why(&short.ck, EXPERT, 8, 256, &mut why).err(), Some(e));
        assert_eq!(
            format!("{EXPERT}.qweight: 1020 bytes, i32 {{ 32, 8 }} needs 1024"),
            why.text()
        );
        refused_tensor(
            &edited(&entries, 2, None, unrelated()),
            EXPERT,
            8,
            256,
            m,
            &format!("{EXPERT}: no qzeros, a GPTQ weight stores it"),
        );
        refused_tensor(
            &edited(&entries, 3, None, unrelated()),
            HEAD,
            8,
            128,
            m,
            &format!("{HEAD}: no qweight, a GPTQ weight stores it"),
        );
        let order = [128usize];
        let gbytes = [0u8; 128 * 4];
        let gidx_name = format!("{HEAD}.g_idx");
        let mut with_g = entries.clone();
        with_g.push(Entry {
            name: &gidx_name,
            dtype: "I32",
            shape: &order,
            bytes: &gbytes,
        });
        refused_tensor(
            &with_g,
            HEAD,
            8,
            128,
            e,
            &format!("{HEAD}.g_idx: i32 {{ 128 }}, act order is not read"),
        );
        // an empty g_idx is what a desc_act false export leaves behind: it
        // is read and kept out of the way
        let none = [0usize];
        let mut with_empty = entries.clone();
        with_empty.push(Entry {
            name: &gidx_name,
            dtype: "I32",
            shape: &none,
            bytes: &[],
        });
        let g = Folder::open(&with_empty);
        let hd = read(&g.ck, HEAD, 8, 128).unwrap();
        let _ = read(&g.ck, EXPERT, 8, 256).unwrap();
        assert_eq!(weight(&hd, 0, 0).to_bits(), (-8.0f64).to_bits());
        assert_eq!(g.ck.unused(), 0);
    }

    /// Upstream: `gptq_test.zig:562  test "gptq: the zero point check reads
    /// both nibbles of every word"`.
    #[test]
    fn the_zero_point_check_reads_both_nibbles_of_every_word() {
        assert_eq!(zeros_off(&[0x77, 0x77, 0x77, 0x77]), None);
        assert_eq!(zeros_off(&[]), None);
        assert_eq!(zeros_off(&[0x77, 0x77]), None);
        assert_eq!(zeros_off(&[0x78, 0x77]), Some(0));
        assert_eq!(zeros_off(&[0x77, 0x87]), Some(1));
        assert_eq!(zeros_off(&[0x77, 0x77, 0x00]), Some(2));
        assert_eq!(zeros_off(&[0x77, 0x7F]), Some(1));
    }
}
