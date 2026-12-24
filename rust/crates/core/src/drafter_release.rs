//! A drafter release: config.json names the target, its adapter and taps, and
//! the drafter's shape; files beside it.
//!
//! Port of `zig/src/core/drafter_release.zig` (229 lines).
//!
//! Adaptations from upstream:
//! - The allocator and arena are gone: strings, tap lists and vocabularies are
//!   owned Rust values, and `Manifest` holds its `Config` directly.
//! - `Why` keeps the same 320-byte ceiling and text accessor in a `String`,
//!   truncating on a UTF-8 boundary instead of a fixed writer buffer.
//! - Upstream's JSON parser accepts overflowing float literals and the strings
//!   `"inf"`/`"-inf"` as non-finite floats, letting `validate` refuse them by
//!   name; `serde_json` rejects overflowing numbers outright, so the parse
//!   normalizes those tokens to strings and the float visitor accepts both
//!   forms. The serde error text is mapped back to upstream's error names
//!   (`UnknownField`, `MissingField`, ...).
//! - The file reads that upstream's layout module performs live here in
//!   `read_limited`, a bounded safe read (no mapping, no unsafe).

use serde::de::{self, Deserializer, Unexpected, Visitor};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::fmt;
use std::io::Read;
use std::path::Path;

/// Upstream: `drafter_release.zig:7  pub const format`.
pub const FORMAT: &str = "tensorfold-drafter";
/// Upstream: `drafter_release.zig:8  pub const version: u32 = 1`.
/// A release with a newer version is refused, never read in part.
pub const VERSION: u32 = 1;

/// Chain steps an eagle3 release may serve a round (its cache keeps this many
/// rows past the context) (`drafter_release.zig:91  most_chain`).
pub const MOST_CHAIN: u32 = 8;

/// Why a check refused the release, kept for the caller's log line (tests read
/// it instead) (`drafter_release.zig:11  Why`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Why {
    text: String,
}

impl Why {
    /// Keep the reason, cut at upstream's 320-byte buffer bound on a UTF-8
    /// boundary.
    pub fn set(&mut self, text: impl Into<String>) {
        let text = text.into();
        let mut end = text.len().min(320);
        while end > 0 && !text.is_char_boundary(end) {
            end -= 1;
        }
        self.text = text[..end].to_owned();
    }

    pub fn text(&self) -> &str {
        &self.text
    }
}

/// The release's refusals, upstream's named errors plus the bounded file I/O
/// of `open`.
#[derive(Debug)]
pub enum Error {
    BadDrafterRelease,
    AdapterMismatch,
    BadRecording,
    RecordingMismatch,
    Io(std::io::Error),
}

impl Error {
    /// Upstream's error name (`error.BadDrafterRelease`, ...).
    pub fn name(&self) -> &'static str {
        match self {
            Error::BadDrafterRelease => "BadDrafterRelease",
            Error::AdapterMismatch => "AdapterMismatch",
            Error::BadRecording => "BadRecording",
            Error::RecordingMismatch => "RecordingMismatch",
            Error::Io(_) => "Io",
        }
    }
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Error::Io(e) => Some(e),
            _ => None,
        }
    }
}

impl From<std::io::Error> for Error {
    fn from(err: std::io::Error) -> Error {
        Error::Io(err)
    }
}

impl PartialEq for Error {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Error::Io(a), Error::Io(b)) => a.kind() == b.kind(),
            (Error::Io(_), _) | (_, Error::Io(_)) => false,
            _ => self.name() == other.name(),
        }
    }
}

/// Read at most `limit` bytes from `dir/name` (upstream's `readFileAlloc` with
/// `.limited`, ported as a bounded safe read).
pub(crate) fn read_limited(dir: &Path, name: &str, limit: usize) -> Result<Vec<u8>, Error> {
    let file = std::fs::File::open(dir.join(name))?;
    let mut bytes = Vec::new();
    file.take(limit as u64 + 1).read_to_end(&mut bytes)?;
    if bytes.len() > limit {
        return Err(Error::Io(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("{name} is over {limit} bytes"),
        )));
    }
    Ok(bytes)
}

/// A JSON error's upstream Zig error name, as far as the messages distinguish
/// them.
pub(crate) fn json_error_name(e: &serde_json::Error) -> &'static str {
    let text = e.to_string();
    if text.contains("unknown field") {
        "UnknownField"
    } else if text.contains("missing field") {
        "MissingField"
    } else if text.contains("duplicate field") {
        "DuplicateField"
    } else if e.is_eof() {
        "UnexpectedEndOfInput"
    } else if text.contains("unknown variant")
        || text.contains("invalid type")
        || text.contains("invalid value")
        || text.contains("number out of range")
    {
        "UnexpectedToken"
    } else if e.is_syntax() {
        "SyntaxError"
    } else {
        "UnexpectedToken"
    }
}

/// A tapped row's element type, as `lanes.Features` gives it and the recorder
/// writes it (`drafter_release.zig:26  Dtype`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Dtype {
    #[serde(rename = "bf16")]
    Bf16,
    #[serde(rename = "f16")]
    F16,
    #[serde(rename = "f32")]
    F32,
}

impl Dtype {
    /// Upstream: `drafter_release.zig:31  pub fn size(d: Dtype) u32`.
    pub fn size(self) -> u32 {
        match self {
            Dtype::F32 => 4,
            Dtype::Bf16 | Dtype::F16 => 2,
        }
    }

    /// Upstream `@tagName`.
    pub fn tag_name(self) -> &'static str {
        match self {
            Dtype::Bf16 => "bf16",
            Dtype::F16 => "f16",
            Dtype::F32 => "f32",
        }
    }
}

/// Which residual stream a tap reads (`drafter_release.zig:35  Stream`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Stream {
    #[serde(rename = "residual")]
    Residual,
}

/// The rows the drafter reads, as the target's `features` gives them and the
/// recorder writes them to `.st` (`drafter_release.zig:38  Taps`).
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Taps {
    /// tap k: the stream after k of the target's layers (k = layers: past the
    /// last layer)
    pub ids: Vec<u32>,
    pub stream: Stream,
    /// by the norm that reads the row next: layer k's input norm, or the final
    /// norm at k = layers
    pub normed: bool,
    pub dtype: Dtype,
    /// the taps in `ids` order, each `target.hidden` wide
    pub row_bytes: u32,
}

/// How the target turns tokens into rows and rows into logits
/// (`drafter_release.zig:47  Adapter`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Adapter {
    pub layers: u32,
    pub hidden: u32,
    pub vocab: u32,
    /// rows = embed[token] x embed_scale
    pub embed_scale: f64,
    /// the head is the embedding: the release ships no `target.head`
    pub tied: bool,
    /// logits = softcap x tanh(logits / softcap); null: none
    pub softcap: Option<f64>,
    /// logits += a bias, shipped as `target.head_bias` for the draft
    /// vocabulary's rows
    pub head_bias: bool,
}

/// Upstream: `drafter_release.zig:57  Target`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Target {
    pub repo: String,
    pub revision: String,
    pub layers: u32,
    pub hidden: u32,
    pub vocab: u32,
    #[serde(deserialize_with = "de_f64")]
    pub embed_scale: f64,
    pub tied: bool,
    #[serde(deserialize_with = "de_opt_f64")]
    pub softcap: Option<f64>,
    pub head_bias: bool,
}

impl Target {
    /// Upstream: `drafter_release.zig:71  adapter(t: Target) Adapter`.
    pub fn adapter(&self) -> Adapter {
        Adapter {
            layers: self.layers,
            hidden: self.hidden,
            vocab: self.vocab,
            embed_scale: self.embed_scale,
            tied: self.tied,
            softcap: self.softcap,
            head_bias: self.head_bias,
        }
    }
}

/// block-drafter: row 0 a chain head on the anchor's row, rows 1.. in the same
/// pass; eagle3: one row a pass (block 1) (`drafter_release.zig:75  Shape`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Shape {
    /// equals target.hidden: the target's head reads the drafter's rows
    pub hidden: u32,
    pub heads: u32,
    pub head_dim: u32,
    pub ffn: u32,
    pub layers: u32,
    /// positions one pass drafts
    pub block: u32,
    /// context rows an anchor attends to
    pub window: u32,
    #[serde(deserialize_with = "de_f64")]
    pub eps: f64,
    /// RoPE base
    #[serde(deserialize_with = "de_f64")]
    pub theta: f64,
    /// 0: no predecessor head
    pub pred_rank: u32,
    /// 0: no spine
    pub spine_rank: u32,
}

/// Upstream: `drafter_release.zig:90  Vocab`.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Vocab {
    pub file: String,
    /// the target's ids the drafter proposes, in head-slice order
    pub size: u32,
}

/// Upstream: `drafter_release.zig:91  Weight`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Weight {
    #[serde(rename = "bf16")]
    Bf16,
    #[serde(rename = "fp8")]
    Fp8,
    #[serde(rename = "nvfp4")]
    Nvfp4,
}

/// Defaults a server may override (`drafter_release.zig:92  Serving`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Serving {
    pub depth: u32,
    pub body: Weight,
    pub head: Weight,
}

/// Upstream: `drafter_release.zig:94  Architecture`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Architecture {
    #[serde(rename = "block-drafter")]
    BlockDrafter,
    #[serde(rename = "eagle3")]
    Eagle3,
}

/// config.json, field for field (`drafter_release.zig:97  Config`).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    pub format: String,
    pub version: u32,
    pub architecture: Architecture,
    pub target: Target,
    pub taps: Taps,
    pub drafter: Shape,
    pub draft_vocab: Vocab,
    pub weights: String,
    pub serving: Serving,
}

/// Upstream: `drafter_release.zig:109  Manifest` (the arena is Rust's own).
#[derive(Clone, Debug, PartialEq)]
pub struct Manifest {
    pub config: Config,
}

impl Manifest {
    /// config.json's text, read and checked; anything outside the format is
    /// refused with `why` naming it (`drafter_release.zig:113  parse`).
    pub fn parse(text: &str, why: &mut Why) -> Result<Manifest, Error> {
        let normalized = normalize_overflow_numbers(text);
        let config: Config = serde_json::from_str(&normalized).map_err(|e| {
            why.set(format!(
                "config.json does not parse as a drafter release ({})",
                json_error_name(&e)
            ));
            Error::BadDrafterRelease
        })?;
        validate(&config, why)?;
        Ok(Manifest { config })
    }
}

/// config.json's text for `c`, as `parse` reads it back
/// (`drafter_release.zig:129  write`).
pub fn write(c: &Config) -> Result<String, serde_json::Error> {
    use serde_json::ser::{PrettyFormatter, Serializer};
    let mut buf = Vec::new();
    let formatter = PrettyFormatter::with_indent(b" ");
    let mut serializer = Serializer::with_formatter(&mut buf, formatter);
    c.serialize(&mut serializer)?;
    Ok(String::from_utf8(buf).expect("serde_json emits UTF-8"))
}

/// The format's own rules, before any file or target is looked at
/// (`drafter_release.zig:137  validate`).
pub fn validate(c: &Config, why: &mut Why) -> Result<(), Error> {
    let t = &c.target;
    let s = &c.drafter;
    if c.format != FORMAT {
        return refuse(why, format!("format \"{}\", not \"{}\"", c.format, FORMAT));
    }
    if c.version != VERSION {
        return refuse(
            why,
            format!(
                "version {}; this build reads version {}",
                c.version, VERSION
            ),
        );
    }
    if t.layers == 0 || t.hidden == 0 || t.vocab == 0 {
        return refuse(
            why,
            "target layers, hidden and vocab must be positive".to_owned(),
        );
    }
    if !positive_finite(t.embed_scale) {
        return refuse(
            why,
            format!(
                "target embed_scale {} is not a positive number",
                t.embed_scale
            ),
        );
    }
    if let Some(cap) = t.softcap {
        if !positive_finite(cap) {
            return refuse(
                why,
                format!("target softcap {cap} is not a positive number"),
            );
        }
    }
    if c.taps.ids.is_empty() {
        return refuse(why, "no taps".to_owned());
    }
    for (i, id) in c.taps.ids.iter().copied().enumerate() {
        if id > t.layers {
            return refuse(
                why,
                format!("tap {id} is past the target's {} layers", t.layers),
            );
        }
        if i > 0 && id <= c.taps.ids[i - 1] {
            return refuse(
                why,
                format!("taps must rise: {id} after {}", c.taps.ids[i - 1]),
            );
        }
    }
    let row = c.taps.ids.len() as u64 * t.hidden as u64 * c.taps.dtype.size() as u64;
    if u64::from(c.taps.row_bytes) != row {
        return refuse(
            why,
            format!(
                "taps row_bytes {}; {} taps of {} {} are {row}",
                c.taps.row_bytes,
                c.taps.ids.len(),
                t.hidden,
                c.taps.dtype.tag_name()
            ),
        );
    }
    if s.hidden != t.hidden {
        return refuse(
            why,
            format!(
                "drafter hidden {} differs from the target's {}, whose head reads it",
                s.hidden, t.hidden
            ),
        );
    }
    if s.heads == 0 || s.head_dim == 0 || s.head_dim % 2 != 0 {
        return refuse(
            why,
            format!(
                "drafter heads {} x head_dim {}: both positive, head_dim even",
                s.heads, s.head_dim
            ),
        );
    }
    if s.ffn == 0 || s.layers == 0 || s.window == 0 {
        return refuse(
            why,
            "drafter ffn, layers and window must be positive".to_owned(),
        );
    }
    let most = match c.architecture {
        Architecture::BlockDrafter => {
            if s.block < 2 {
                return refuse(
                    why,
                    format!(
                        "drafter block {}: a block drafts at least 2 positions",
                        s.block
                    ),
                );
            }
            s.block
        }
        Architecture::Eagle3 => {
            if s.block != 1 || s.pred_rank != 0 || s.spine_rank != 0 {
                return refuse(
                    why,
                    "an eagle3 drafter drafts one row a pass: block 1, no pred_rank or spine_rank"
                        .to_owned(),
                );
            }
            MOST_CHAIN
        }
    };
    if !positive_finite(s.eps) {
        return refuse(
            why,
            format!("drafter eps {} is not a positive number", s.eps),
        );
    }
    if !positive_finite(s.theta) {
        return refuse(
            why,
            format!("drafter theta {} is not a positive number", s.theta),
        );
    }
    if c.serving.depth == 0 || c.serving.depth > most {
        return refuse(
            why,
            format!("serving depth {} outside 1..{most}", c.serving.depth),
        );
    }
    if c.draft_vocab.size == 0 || c.draft_vocab.size > t.vocab {
        return refuse(
            why,
            format!(
                "draft vocab of {} outside 1..{}",
                c.draft_vocab.size, t.vocab
            ),
        );
    }
    for name in [&c.draft_vocab.file, &c.weights] {
        if !plain_name(name) {
            return refuse(
                why,
                format!("\"{name}\" is not a file name in the release folder"),
            );
        }
    }
    Ok(())
}

/// The release fits the target the server loaded: every adapter field equal,
/// else the first that differs is named (`drafter_release.zig:189  check`).
pub fn check(c: &Config, have: Adapter, why: &mut Why) -> Result<(), Error> {
    let want = c.target.adapter();
    if want.layers != have.layers {
        return mismatch(why, "layers", want.layers, have.layers);
    }
    if want.hidden != have.hidden {
        return mismatch(why, "hidden", want.hidden, have.hidden);
    }
    if want.vocab != have.vocab {
        return mismatch(why, "vocab", want.vocab, have.vocab);
    }
    if want.embed_scale != have.embed_scale {
        return mismatch(why, "embed_scale", want.embed_scale, have.embed_scale);
    }
    if want.tied != have.tied {
        return mismatch(why, "tied", want.tied, have.tied);
    }
    if want.softcap != have.softcap {
        return mismatch(
            why,
            "softcap",
            fmt_opt_f64(want.softcap),
            fmt_opt_f64(have.softcap),
        );
    }
    if want.head_bias != have.head_bias {
        return mismatch(why, "head_bias", want.head_bias, have.head_bias);
    }
    Ok(())
}

fn mismatch(
    why: &mut Why,
    field: &str,
    want: impl fmt::Display,
    have: impl fmt::Display,
) -> Result<(), Error> {
    why.set(format!(
        "the release was trained against target {field} = {want}; the loaded target has {have}"
    ));
    Err(Error::AdapterMismatch)
}

fn fmt_opt_f64(value: Option<f64>) -> String {
    match value {
        None => "null".to_owned(),
        Some(v) => format!("{v}"),
    }
}

/// A recording's `.json` has this release's taps, row bytes and dtype; one
/// without rows has no layout to compare (`drafter_release.zig:202
/// checkRecording`).
pub fn check_recording(c: &Config, text: &str, why: &mut Why) -> Result<(), Error> {
    #[derive(Deserialize)]
    struct Rec {
        rows: u64,
        taps: Vec<u32>,
        row_bytes: u32,
        dtype: String,
    }
    let r: Rec = serde_json::from_str(text).map_err(|e| {
        why.set(format!(
            "the recording's .json does not parse ({})",
            json_error_name(&e)
        ));
        Error::BadRecording
    })?;
    if r.taps != c.taps.ids {
        return refuse_as(
            why,
            Error::RecordingMismatch,
            format!(
                "recorded taps {}, release taps {}",
                fmt_u32_slice(&r.taps),
                fmt_u32_slice(&c.taps.ids)
            ),
        );
    }
    if r.rows == 0 {
        return Ok(());
    }
    if r.row_bytes != c.taps.row_bytes {
        return refuse_as(
            why,
            Error::RecordingMismatch,
            format!(
                "recorded row_bytes {}, release {}",
                r.row_bytes, c.taps.row_bytes
            ),
        );
    }
    let release_dtype = c.taps.dtype.tag_name();
    if r.dtype != release_dtype {
        return refuse_as(
            why,
            Error::RecordingMismatch,
            format!("recorded dtype \"{}\", release {release_dtype}", r.dtype),
        );
    }
    Ok(())
}

/// draft_vocab.json: a JSON array of `size` distinct target ids, each below
/// the target's vocab (`drafter_release.zig:226  parseVocab`).
pub fn parse_vocab(c: &Config, text: &str, why: &mut Why) -> Result<Vec<u32>, Error> {
    let ids: Vec<u32> = serde_json::from_str(text).map_err(|e| {
        why.set(format!(
            "{} is not a JSON array of token ids ({})",
            c.draft_vocab.file,
            json_error_name(&e)
        ));
        Error::BadDrafterRelease
    })?;
    if ids.len() != c.draft_vocab.size as usize {
        return refuse(
            why,
            format!(
                "{} has {} ids; config.json says {}",
                c.draft_vocab.file,
                ids.len(),
                c.draft_vocab.size
            ),
        );
    }
    let mut seen = HashSet::with_capacity(ids.len());
    for id in ids.iter().copied() {
        if id >= c.target.vocab {
            return refuse(
                why,
                format!(
                    "draft id {id} is past the target's vocab of {}",
                    c.target.vocab
                ),
            );
        }
        if !seen.insert(id) {
            return refuse(why, format!("draft id {id} appears twice"));
        }
    }
    Ok(ids)
}

/// Upstream's `(v > 0) and isFinite(v)` tests, rejecting zero, negatives,
/// infinities and NaN.
fn positive_finite(v: f64) -> bool {
    v.is_finite() && v > 0.0
}

/// Upstream: `drafter_release.zig:243  fn plainName`.
fn plain_name(name: &str) -> bool {
    if name.is_empty() || name == "." || name == ".." {
        return false;
    }
    !name.contains('/') && !name.contains('\\')
}

/// Upstream: `drafter_release.zig:249  fn refuse`.
fn refuse<T>(why: &mut Why, text: String) -> Result<T, Error> {
    refuse_as(why, Error::BadDrafterRelease, text)
}

fn refuse_as<T>(why: &mut Why, err: Error, text: String) -> Result<T, Error> {
    why.set(text);
    Err(err)
}

/// Upstream `{any}` formatting of a slice of u32s: `{ 1, 2, 3 }`.
fn fmt_u32_slice(ids: &[u32]) -> String {
    let mut out = String::from("{ ");
    for (i, id) in ids.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        out.push_str(&id.to_string());
    }
    out.push_str(" }");
    out
}

/// Upstream `std.json` accepts numeric literals whose float value overflows to
/// infinity and the strings `"inf"`/`"-inf"`/`"nan"`. `serde_json` refuses the
/// former during lexing, so overflowing numeric tokens are quoted here and
/// parsed by the float visitors below.
pub(crate) fn normalize_overflow_numbers_public(text: &str) -> String {
    normalize_overflow_numbers(text)
}

/// The release float visitor, exposed to the published-release parser for its
/// `eps`/`theta` fields.
pub(crate) fn de_f64_public<'de, D>(deserializer: D) -> Result<f64, D::Error>
where
    D: Deserializer<'de>,
{
    de_f64(deserializer)
}

fn normalize_overflow_numbers(text: &str) -> String {
    let bytes = text.as_bytes();
    let mut out: Vec<u8> = Vec::with_capacity(bytes.len());
    let mut i = 0usize;
    let mut in_string = false;
    while i < bytes.len() {
        let c = bytes[i];
        if in_string {
            out.push(c);
            if c == b'\\' && i + 1 < bytes.len() {
                out.push(bytes[i + 1]);
                i += 2;
                continue;
            }
            if c == b'"' {
                in_string = false;
            }
            i += 1;
            continue;
        }
        if c == b'"' {
            in_string = true;
            out.push(c);
            i += 1;
            continue;
        }
        if c == b'-' || c.is_ascii_digit() {
            let start = i;
            i += 1;
            while i < bytes.len()
                && matches!(bytes[i], b'0'..=b'9' | b'.' | b'e' | b'E' | b'+' | b'-')
            {
                i += 1;
            }
            let token = &text[start..i];
            let overflows = token.parse::<f64>().is_ok_and(|v| v.is_infinite());
            if overflows {
                out.push(b'"');
                out.extend_from_slice(token.as_bytes());
                out.push(b'"');
            } else {
                out.extend_from_slice(token.as_bytes());
            }
            continue;
        }
        out.push(c);
        i += 1;
    }
    String::from_utf8(out).expect("input text is UTF-8 and only ASCII quotes are inserted")
}

fn de_f64<'de, D>(deserializer: D) -> Result<f64, D::Error>
where
    D: Deserializer<'de>,
{
    struct FloatVisitor;

    impl Visitor<'_> for FloatVisitor {
        type Value = f64;

        fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str("a number or \"inf\"")
        }

        fn visit_f64<E>(self, value: f64) -> Result<f64, E>
        where
            E: de::Error,
        {
            Ok(value)
        }

        fn visit_i64<E>(self, value: i64) -> Result<f64, E>
        where
            E: de::Error,
        {
            Ok(value as f64)
        }

        fn visit_u64<E>(self, value: u64) -> Result<f64, E>
        where
            E: de::Error,
        {
            Ok(value as f64)
        }

        fn visit_str<E>(self, value: &str) -> Result<f64, E>
        where
            E: de::Error,
        {
            value
                .parse::<f64>()
                .map_err(|_| E::invalid_value(Unexpected::Str(value), &self))
        }
    }

    deserializer.deserialize_any(FloatVisitor)
}

fn de_opt_f64<'de, D>(deserializer: D) -> Result<Option<f64>, D::Error>
where
    D: Deserializer<'de>,
{
    struct OptVisitor;

    impl<'de> Visitor<'de> for OptVisitor {
        type Value = Option<f64>;

        fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            f.write_str("null, a number or \"inf\"")
        }

        fn visit_unit<E>(self) -> Result<Option<f64>, E>
        where
            E: de::Error,
        {
            Ok(None)
        }

        fn visit_none<E>(self) -> Result<Option<f64>, E>
        where
            E: de::Error,
        {
            Ok(None)
        }

        fn visit_some<D>(self, deserializer: D) -> Result<Option<f64>, D::Error>
        where
            D: Deserializer<'de>,
        {
            de_f64(deserializer).map(Some)
        }

        fn visit_f64<E>(self, value: f64) -> Result<Option<f64>, E>
        where
            E: de::Error,
        {
            Ok(Some(value))
        }

        fn visit_i64<E>(self, value: i64) -> Result<Option<f64>, E>
        where
            E: de::Error,
        {
            Ok(Some(value as f64))
        }

        fn visit_u64<E>(self, value: u64) -> Result<Option<f64>, E>
        where
            E: de::Error,
        {
            Ok(Some(value as f64))
        }

        fn visit_str<E>(self, value: &str) -> Result<Option<f64>, E>
        where
            E: de::Error,
        {
            value
                .parse::<f64>()
                .map(Some)
                .map_err(|_| E::invalid_value(Unexpected::Str(value), &self))
        }
    }

    deserializer.deserialize_any(OptVisitor)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Kolibri-1's block drafter in this format: taps after layers 45, 48 and
    /// 50 of 50, the last normed by the final norm
    /// (`drafter_release_test.zig:11`).
    const KOLIBRI: &str = r#"{"format": "tensorfold-drafter", "version": 1, "architecture": "block-drafter",
 "target": {"repo": "Aleph-Alpha/Kolibri-1", "revision": "e52eb4627d11516b0c01de49210ab5a4e4061444",
  "layers": 50, "hidden": 2560, "vocab": 128000, "embed_scale": 1.0, "tied": false, "softcap": null, "head_bias": false},
 "taps": {"ids": [45, 48, 50], "stream": "residual", "normed": true, "dtype": "bf16", "row_bytes": 15360},
 "drafter": {"hidden": 2560, "heads": 20, "head_dim": 128, "ffn": 6144, "layers": 4, "block": 4, "window": 2048,
  "eps": 1e-6, "theta": 10000.0, "pred_rank": 256, "spine_rank": 256},
 "draft_vocab": {"file": "draft_vocab.json", "size": 60614}, "weights": "model.safetensors",
 "serving": {"depth": 2, "body": "fp8", "head": "nvfp4"}}"#;

    /// Nemotron 3.5 Lightning's adapter and its one tap, the final norm's
    /// rows; the drafter's shape is a placeholder (`drafter_release_test.zig:22`).
    const NEMOTRON: &str = r#"{"format": "tensorfold-drafter", "version": 1, "architecture": "block-drafter",
 "target": {"repo": "TensorFold/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-MLX-4bit", "revision": "d9d758fb83953437f7263256b0d96157e2a348b8",
  "layers": 52, "hidden": 2688, "vocab": 131072, "embed_scale": 1.0, "tied": false, "softcap": null, "head_bias": false},
 "taps": {"ids": [52], "stream": "residual", "normed": true, "dtype": "bf16", "row_bytes": 5376},
 "drafter": {"hidden": 2688, "heads": 21, "head_dim": 128, "ffn": 5376, "layers": 2, "block": 4, "window": 2048,
  "eps": 1e-5, "theta": 10000.0, "pred_rank": 0, "spine_rank": 0},
 "draft_vocab": {"file": "draft_vocab.json", "size": 32768}, "weights": "model.safetensors",
 "serving": {"depth": 2, "body": "bf16", "head": "bf16"}}"#;

    /// A recorder `.json` of one Nemotron stream: 163 rows of the final norm's
    /// bf16 rows (`drafter_release_test.zig:33`).
    const RECORDED: &str = r#"{"rows":163,"first_row":0,"prompt_len":36,"taps":[52],"row_bytes":5376,"dtype":"bf16","top_k":0,"gap":null}"#;

    const NEMOTRON_ADAPTER: Adapter = Adapter {
        layers: 52,
        hidden: 2688,
        vocab: 131072,
        embed_scale: 1.0,
        tied: false,
        softcap: None,
        head_bias: false,
    };

    fn expect_refused(text: &str, err: &str, words: &[&str]) {
        let mut why = Why::default();
        let got = Manifest::parse(text, &mut why);
        let e = got.expect_err("the manifest should be refused");
        assert_eq!(
            e.name(),
            err,
            "wrong refusal: {e:?}, why \"{}\"",
            why.text()
        );
        expect_names(&why, words);
    }

    fn expect_names(why: &Why, words: &[&str]) {
        for word in words {
            assert!(
                why.text().contains(word),
                "refusal \"{}\" does not name \"{word}\"",
                why.text()
            );
        }
    }

    /// `base` with `from` replaced by `to`; the test fails if `from` is not
    /// there (`drafter_release_test.zig:58`).
    fn edited(base: &str, from: &str, to: &str) -> String {
        assert!(base.contains(from), "TestEditNotFound");
        base.replace(from, to)
    }

    fn expect_edit(from: &str, to: &str, words: &[&str]) {
        let text = edited(KOLIBRI, from, to);
        expect_refused(&text, "BadDrafterRelease", words);
    }

    /// Upstream `drafter_release_test.zig:72`: "Kolibri's and Nemotron's
    /// releases parse, and written back they read the same".
    #[test]
    fn kolibris_and_nemotrons_releases_parse_and_written_back_they_read_the_same() {
        for text in [KOLIBRI, NEMOTRON] {
            let mut why = Why::default();
            let m = Manifest::parse(text, &mut why).expect("manifest parses");
            let back_text = write(&m.config).expect("config writes");
            let mut why = Why::default();
            let back = Manifest::parse(&back_text, &mut why).expect("written config parses");
            let again_text = write(&back.config).expect("config writes again");
            let mut why = Why::default();
            let again =
                Manifest::parse(&again_text, &mut why).expect("twice-written config parses");
            assert_eq!(m.config.target.adapter(), again.config.target.adapter());
            assert_eq!(m.config.target.adapter().layers, again.config.target.layers);
            assert_eq!(m.config.taps.ids, again.config.taps.ids);
            assert_eq!(m.config.taps.row_bytes, again.config.taps.row_bytes);
            assert_eq!(m.config.taps.normed, again.config.taps.normed);
            assert_eq!(m.config.drafter, again.config.drafter);
            assert_eq!(m.config.serving, again.config.serving);
            assert_eq!(m.config.target.revision, again.config.target.revision);
            assert_eq!(m.config.draft_vocab.file, again.config.draft_vocab.file);
        }
        let mut why = Why::default();
        let k = Manifest::parse(KOLIBRI, &mut why).expect("Kolibri parses");
        assert_eq!(k.config.taps.ids, vec![45, 48, 50]);
        assert_eq!(k.config.target.softcap, None);
    }

    /// Upstream `drafter_release_test.zig:97`: "a manifest outside the format
    /// is refused, naming what is wrong".
    #[test]
    fn a_manifest_outside_the_format_is_refused_naming_what_is_wrong() {
        expect_edit(
            "\"tensorfold-drafter\"",
            "\"kolibri1-block-drafter\"",
            &["kolibri1-block-drafter"],
        );
        expect_edit(
            "\"version\": 1",
            "\"version\": 2",
            &["version 2", "version 1"],
        );
        expect_edit("[45, 48, 50]", "[45, 50, 48]", &["rise", "48 after 50"]);
        expect_edit("[45, 48, 50]", "[45, 48, 51]", &["tap 51", "50 layers"]);
        expect_edit("[45, 48, 50]", "[45, 45, 50]", &["rise", "45 after 45"]);
        expect_edit(
            "\"row_bytes\": 15360",
            "\"row_bytes\": 7680",
            &["row_bytes 7680", "15360"],
        );
        expect_edit(
            "\"dtype\": \"bf16\"",
            "\"dtype\": \"f32\"",
            &["row_bytes 15360", "30720"],
        );
        expect_edit(
            "{\"hidden\": 2560, \"heads\"",
            "{\"hidden\": 2048, \"heads\"",
            &["drafter hidden 2048", "2560"],
        );
        expect_edit("\"head_dim\": 128", "\"head_dim\": 127", &["head_dim 127"]);
        expect_edit("\"block\": 4", "\"block\": 1", &["block 1"]);
        expect_edit("\"depth\": 2", "\"depth\": 5", &["depth 5", "1..4"]);
        expect_edit("\"softcap\": null", "\"softcap\": 0", &["softcap 0"]);
        expect_edit(
            "\"embed_scale\": 1.0",
            "\"embed_scale\": -1.0",
            &["embed_scale -1"],
        );
        expect_edit("\"eps\": 1e-6", "\"eps\": 0", &["drafter eps 0"]);
        expect_edit("\"theta\": 10000.0", "\"theta\": -1", &["drafter theta -1"]);
        expect_edit("\"eps\": 1e-6", "\"eps\": 1e5000", &["drafter eps inf"]);
        expect_edit(
            "\"theta\": 10000.0",
            "\"theta\": 1e5000",
            &["drafter theta inf"],
        );
        expect_edit(
            "\"theta\": 10000.0",
            "\"theta\": \"inf\"",
            &["drafter theta inf"],
        );
        expect_edit("\"size\": 60614", "\"size\": 128001", &["128001", "128000"]);
        expect_edit(
            "\"model.safetensors\"",
            "\"../model.safetensors\"",
            &["../model.safetensors"],
        );
        expect_edit("\"draft_vocab.json\"", "\"\"", &["is not a file name"]);
        expect_edit("\"ids\": [45, 48, 50]", "\"ids\": []", &["no taps"]);
        expect_edit(
            "\"stream\": \"residual\"",
            "\"stream\": \"lane0\"",
            &["does not parse"],
        );
        expect_edit(
            "\"head_bias\": false}",
            "\"head_bias\": false, \"bias\": 1}",
            &["UnknownField"],
        );
        expect_edit(", \"head_bias\": false", "", &["MissingField"]);
        expect_edit("\"tied\": false", "\"tied\": \"no\"", &["does not parse"]);
    }

    /// Upstream `drafter_release_test.zig:126`: "a release is refused for a
    /// target whose adapter differs, naming the field".
    #[test]
    fn a_release_is_refused_for_a_target_whose_adapter_differs_naming_the_field() {
        let mut why = Why::default();
        let m = Manifest::parse(NEMOTRON, &mut why).expect("Nemotron parses");
        check(&m.config, NEMOTRON_ADAPTER, &mut why).expect("the same adapter fits");
        let cases: [(&str, Adapter); 6] = [
            (
                "tied",
                Adapter {
                    tied: true,
                    ..NEMOTRON_ADAPTER
                },
            ),
            (
                "softcap",
                Adapter {
                    softcap: Some(30.0),
                    ..NEMOTRON_ADAPTER
                },
            ),
            (
                "head_bias",
                Adapter {
                    head_bias: true,
                    ..NEMOTRON_ADAPTER
                },
            ),
            (
                "embed_scale",
                Adapter {
                    embed_scale: 51.84,
                    ..NEMOTRON_ADAPTER
                },
            ),
            (
                "layers",
                Adapter {
                    layers: 50,
                    ..NEMOTRON_ADAPTER
                },
            ),
            (
                "vocab",
                Adapter {
                    vocab: 128000,
                    ..NEMOTRON_ADAPTER
                },
            ),
        ];
        for (field, adapter) in cases {
            why = Why::default();
            let err =
                check(&m.config, adapter, &mut why).expect_err("a differing adapter is refused");
            assert_eq!(err.name(), "AdapterMismatch");
            expect_names(&why, &[&format!("target {field} =")]);
        }
    }

    /// Upstream `drafter_release_test.zig:146`: "the recorder's .json and the
    /// release agree on taps, row bytes and dtype, or the recording is
    /// refused".
    #[test]
    fn the_recorders_json_and_the_release_agree_on_taps_row_bytes_and_dtype_or_the_recording_is_refused()
     {
        let mut why = Why::default();
        let m = Manifest::parse(NEMOTRON, &mut why).expect("Nemotron parses");
        check_recording(&m.config, RECORDED, &mut why).expect("the recording matches");
        check_recording(
            &m.config,
            "{\"rows\":0,\"first_row\":0,\"prompt_len\":4,\"taps\":[52],\"row_bytes\":0,\"dtype\":\"\",\"top_k\":0,\"gap\":\"a write failed\"}",
            &mut why,
        )
        .expect("a recording without rows has no layout to compare");
        for (from, to, word) in [
            ("\"taps\":[52]", "\"taps\":[51]", "recorded taps"),
            (
                "\"row_bytes\":5376",
                "\"row_bytes\":2688",
                "recorded row_bytes 2688",
            ),
            (
                "\"dtype\":\"bf16\"",
                "\"dtype\":\"f32\"",
                "recorded dtype \"f32\"",
            ),
        ] {
            let text = edited(RECORDED, from, to);
            let err = check_recording(&m.config, &text, &mut why)
                .expect_err("a differing recording is refused");
            assert_eq!(err.name(), "RecordingMismatch");
            expect_names(&why, &[word]);
        }
        let err = check_recording(&m.config, "{\"rows\":1}", &mut why)
            .expect_err("a recording missing its layout is refused");
        assert_eq!(err.name(), "BadRecording");
    }

    /// Upstream `drafter_release_test.zig:165`: "the draft vocabulary is
    /// distinct target ids, as many as config.json says".
    #[test]
    fn the_draft_vocabulary_is_distinct_target_ids_as_many_as_config_json_says() {
        let mut why = Why::default();
        let text = edited(NEMOTRON, "\"size\": 32768", "\"size\": 3");
        let m = Manifest::parse(&text, &mut why).expect("manifest parses");
        let ids = parse_vocab(&m.config, "[11, 2, 131071]", &mut why)
            .expect("distinct ids in range parse");
        assert_eq!(ids, vec![11, 2, 131071]);
        for (bad, word) in [
            ("[11, 2]", "has 2 ids"),
            ("[11, 2, 11]", "11 appears twice"),
            ("[11, 2, 131072]", "131072 is past"),
            ("[11, 2, -1]", "not a JSON array"),
        ] {
            let err = parse_vocab(&m.config, bad, &mut why)
                .expect_err("a bad draft vocabulary is refused");
            assert_eq!(err.name(), "BadDrafterRelease");
            expect_names(&why, &[word]);
        }
    }

    // --- drafter_folder_test.zig walks, over drafter_layout ---------------- //

    /// A small release folder written and read whole
    /// (`drafter_folder_test.zig:8`): a tensor missing, extra or misshapen, or
    /// a bad vocab, is refused.
    const SMALL: &str = r#"{"format": "tensorfold-drafter", "version": 1, "architecture": "block-drafter",
 "target": {"repo": "test/small", "revision": "0", "layers": 4, "hidden": 8, "vocab": 16,
  "embed_scale": 2.0, "tied": false, "softcap": 30.0, "head_bias": true},
 "taps": {"ids": [3, 4], "stream": "residual", "normed": true, "dtype": "f32", "row_bytes": 64},
 "drafter": {"hidden": 8, "heads": 2, "head_dim": 4, "ffn": 16, "layers": 2, "block": 3, "window": 8,
  "eps": 1e-6, "theta": 10000.0, "pred_rank": 2, "spine_rank": 2},
 "draft_vocab": {"file": "draft_vocab.json", "size": 5}, "weights": "model.safetensors",
 "serving": {"depth": 2, "body": "bf16", "head": "bf16"}}"#;

    struct TempDir {
        path: std::path::PathBuf,
    }

    impl TempDir {
        fn new(label: &str) -> TempDir {
            use std::sync::atomic::{AtomicU64, Ordering};
            static NEXT: AtomicU64 = AtomicU64::new(0);
            let n = NEXT.fetch_add(1, Ordering::Relaxed);
            let path =
                std::env::temp_dir().join(format!("tf-drafter-{label}-{}-{n}", std::process::id()));
            std::fs::create_dir_all(&path).expect("temp dir creates");
            TempDir { path }
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }

    fn safetensors_image(
        want: &[crate::drafter_layout::Want],
        skip: Option<&str>,
        extra: Option<&str>,
        bend: Option<&str>,
    ) -> Vec<u8> {
        use std::fmt::Write as _;
        let mut header = String::from("{");
        let mut at: usize = 0;
        let mut first = true;
        for w in want {
            if skip == Some(w.name.as_str()) {
                continue;
            }
            let rows = if bend == Some(w.name.as_str()) {
                w.shape[0] + 1
            } else {
                w.shape[0]
            };
            let n = 2 * rows * if w.rank == 2 { w.shape[1] } else { 1 };
            if !first {
                header.push(',');
            }
            first = false;
            if w.rank == 2 {
                write!(
                    header,
                    "\"{}\":{{\"dtype\":\"BF16\",\"shape\":[{},{}],\"data_offsets\":[{},{}]}}",
                    w.name,
                    rows,
                    w.shape[1],
                    at,
                    at + n
                )
                .expect("header writes");
            } else {
                write!(
                    header,
                    "\"{}\":{{\"dtype\":\"BF16\",\"shape\":[{}],\"data_offsets\":[{},{}]}}",
                    w.name,
                    rows,
                    at,
                    at + n
                )
                .expect("header writes");
            }
            at += n;
        }
        if let Some(name) = extra {
            write!(
                header,
                ",\"{name}\":{{\"dtype\":\"BF16\",\"shape\":[8],\"data_offsets\":[{},{}]}}",
                at,
                at + 16
            )
            .expect("header writes");
            at += 16;
        }
        header.push('}');
        let mut out = vec![0u8; 8 + header.len() + at];
        out[..8].copy_from_slice(&(header.len() as u64).to_le_bytes());
        out[8..8 + header.len()].copy_from_slice(header.as_bytes());
        out
    }

    #[derive(Default)]
    struct FolderCase {
        config: Option<String>,
        vocab: Option<String>,
        skip: Option<String>,
        extra: Option<String>,
        bend: Option<String>,
    }

    fn open_folder_case(
        case: &FolderCase,
        why: &mut Why,
    ) -> Result<crate::drafter_layout::Release, Error> {
        let config = case.config.as_deref().unwrap_or(SMALL);
        let vocab = case.vocab.as_deref().unwrap_or("[3, 1, 4, 15, 9]");
        let mut cfg_why = Why::default();
        let m = Manifest::parse(config, &mut cfg_why).expect("fixture config parses");
        let want = crate::drafter_layout::expected(&m.config);
        let bytes = safetensors_image(
            &want,
            case.skip.as_deref(),
            case.extra.as_deref(),
            case.bend.as_deref(),
        );
        let tmp = TempDir::new("folder");
        std::fs::write(tmp.path.join("config.json"), config).expect("config writes");
        std::fs::write(tmp.path.join("draft_vocab.json"), vocab).expect("vocab writes");
        std::fs::write(tmp.path.join("model.safetensors"), bytes).expect("weights write");
        crate::drafter_layout::Release::open(&tmp.path, why)
    }

    fn expect_folder_refused(case: FolderCase, words: &[&str]) {
        let mut why = Why::default();
        let err = match open_folder_case(&case, &mut why) {
            Ok(_) => panic!("the release folder should be refused"),
            Err(e) => e,
        };
        assert_eq!(err.name(), "BadDrafterRelease");
        expect_names(&why, words);
    }

    /// Upstream `drafter_folder_test.zig:78`: "a whole release folder opens:
    /// config, vocab in order, and every tensor the config implies".
    #[test]
    fn a_whole_release_folder_opens_config_vocab_in_order_and_every_tensor_the_config_implies() {
        let mut why = Why::default();
        let r = open_folder_case(&FolderCase::default(), &mut why).expect("folder opens");
        assert_eq!(r.vocab, vec![3, 1, 4, 15, 9]);
        assert_eq!(r.manifest.config.target.softcap, Some(30.0));
        let want = crate::drafter_layout::expected(&r.manifest.config);
        assert_eq!(want.len(), 3 + 3 + 2 * 12 + 1 + 3 + 3);
    }

    /// Upstream `drafter_folder_test.zig:90`: "a release folder missing,
    /// adding or misshaping a tensor is refused, naming it".
    #[test]
    fn a_release_folder_missing_adding_or_misshaping_a_tensor_is_refused_naming_it() {
        expect_folder_refused(
            FolderCase {
                skip: Some("target.head_bias".to_owned()),
                ..FolderCase::default()
            },
            &["target.head_bias"],
        );
        expect_folder_refused(
            FolderCase {
                skip: Some("layers.1.nc.w".to_owned()),
                ..FolderCase::default()
            },
            &["layers.1.nc.w"],
        );
        expect_folder_refused(
            FolderCase {
                skip: Some("spine_u.0.weight".to_owned()),
                ..FolderCase::default()
            },
            &["spine_u.0.weight"],
        );
        expect_folder_refused(
            FolderCase {
                extra: Some("inp.weight".to_owned()),
                ..FolderCase::default()
            },
            &["inp.weight", "does not name"],
        );
        expect_folder_refused(
            FolderCase {
                bend: Some("fuse.weight".to_owned()),
                ..FolderCase::default()
            },
            &["fuse.weight", "{ 9, 16 }", "{ 8, 16 }"],
        );
        expect_folder_refused(
            FolderCase {
                bend: Some("target.head".to_owned()),
                ..FolderCase::default()
            },
            &["target.head is { 6, 8 }"],
        );
        expect_folder_refused(
            FolderCase {
                vocab: Some("[3, 1, 4, 15, 3]".to_owned()),
                ..FolderCase::default()
            },
            &["3 appears twice"],
        );
    }

    /// Upstream `drafter_folder_test.zig:100`: "a tied head ships no
    /// target.head, and one shipped anyway is refused".
    #[test]
    fn a_tied_head_ships_no_target_head_and_one_shipped_anyway_is_refused() {
        let tied = SMALL.replace("\"tied\": false", "\"tied\": true");
        let mut why = Why::default();
        let r = open_folder_case(
            &FolderCase {
                config: Some(tied.clone()),
                ..FolderCase::default()
            },
            &mut why,
        )
        .expect("a tied release opens");
        drop(r);
        expect_folder_refused(
            FolderCase {
                config: Some(tied),
                extra: Some("target.head".to_owned()),
                ..FolderCase::default()
            },
            &["target.head"],
        );
    }
}
