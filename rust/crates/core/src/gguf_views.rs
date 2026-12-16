//! Typed, borrowed GGUF metadata views. Absent settings stay absent; family
//! adapters choose defaults.
//!
//! Port of `zig/src/core/gguf_views.zig` (106 lines). Upstream's `doc: anytype`
//! (something with `get(key)` and a `metadata` slice) becomes the
//! [`Document`] trait, whose implementations are the ported reader's job;
//! `meta.Value` is [`crate::gguf_value::Value`], and the module's error names
//! are the same set, with the reader's type mismatch mapped onto
//! [`Error::MetadataTypeMismatch`]. Upstream's walks for these views live in
//! `gguf_test.zig` beside the GGUF parser, which this port has not reached,
//! so the walks here drive the views directly over a fake document.

use crate::gguf_value::{self, Array, Kind, Value};

/// A borrowed metadata document: the views' only requirement of the reader.
pub trait Document<'a> {
    /// The value under `key`, if the document has it.
    fn get(&self, key: &str) -> Option<Value<'a>>;
    /// Every entry, in file order (upstream's `doc.metadata`).
    fn metadata(&self) -> &[Entry<'a>];
}

/// One metadata entry.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Entry<'a> {
    pub key: &'a [u8],
    pub value: Value<'a>,
}

/// Why a view refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    MissingArchitecture,
    InvalidArchitecture,
    MetadataTypeMismatch,
    TokenizerLengthMismatch,
    TokenIdOutsideVocabulary,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::MissingArchitecture => "MissingArchitecture",
            Error::InvalidArchitecture => "InvalidArchitecture",
            Error::MetadataTypeMismatch => "MetadataTypeMismatch",
            Error::TokenizerLengthMismatch => "TokenizerLengthMismatch",
            Error::TokenIdOutsideVocabulary => "TokenIdOutsideVocabulary",
        })
    }
}

impl std::error::Error for Error {}

impl From<gguf_value::Error> for Error {
    fn from(_: gguf_value::Error) -> Self {
        Error::MetadataTypeMismatch
    }
}

/// The model's shape settings a family adapter reads; each absent one is the
/// adapter's to default.
///
/// Upstream: `gguf_views.zig:5  pub const Config`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Config<'a> {
    pub architecture: &'a [u8],
    pub layers: Option<u64>,
    pub embedding: Option<u64>,
    pub feed_forward: Option<u64>,
    pub heads: Option<u64>,
    pub kv_heads: Option<u64>,
    pub key_length: Option<u64>,
    pub value_length: Option<u64>,
    pub context: Option<u64>,
    pub rope_dimensions: Option<u64>,
    pub rope_base: Option<f64>,
    pub rope_scaling: Option<&'a [u8]>,
    pub rope_factor: Option<f64>,
    pub rope_original_context: Option<u64>,
    pub rope_finetuned: Option<bool>,
    pub rms_epsilon: Option<f64>,
    pub layer_norm_epsilon: Option<f64>,
}

/// Upstream: `gguf_views.zig:24  fn string`.
fn string(v: Option<Value<'_>>) -> Result<Option<&'_ [u8]>, Error> {
    match v {
        None => Ok(None),
        Some(Value::String(s)) => Ok(Some(s)),
        Some(_) => Err(Error::MetadataTypeMismatch),
    }
}

/// Upstream: `gguf_views.zig:28  fn integer`.
fn integer(v: Option<Value<'_>>) -> Result<Option<u64>, Error> {
    match v {
        Some(x) => Ok(Some(x.unsigned()?)),
        None => Ok(None),
    }
}

/// Upstream: `gguf_views.zig:31  fn real`.
fn real(v: Option<Value<'_>>) -> Result<Option<f64>, Error> {
    match v {
        Some(x) => Ok(Some(x.float()?)),
        None => Ok(None),
    }
}

/// Upstream: `gguf_views.zig:34  fn boolean`.
fn boolean(v: Option<Value<'_>>) -> Result<Option<bool>, Error> {
    match v {
        None => Ok(None),
        Some(Value::Boolean(b)) => Ok(Some(b)),
        Some(_) => Err(Error::MetadataTypeMismatch),
    }
}

/// No temporary keys or allocations. Nonstandard and per-layer array
/// settings remain available through [`Document::get`].
///
/// Upstream: `gguf_views.zig:39  pub fn scoped`.
pub fn scoped<'a>(
    doc: &impl Document<'a>,
    architecture: &[u8],
    suffix: &[u8],
) -> Option<Value<'a>> {
    for e in doc.metadata() {
        if e.key.len() <= architecture.len() || !e.key.starts_with(architecture) {
            continue;
        }
        if e.key[architecture.len()] == b'.' && e.key[architecture.len() + 1..] == *suffix {
            return Some(e.value);
        }
    }
    None
}

/// The model's shape settings under its own architecture.
///
/// Upstream: `gguf_views.zig:46  pub fn config`.
///
/// # Errors
/// [`Error::MissingArchitecture`], [`Error::InvalidArchitecture`] (empty or
/// NUL-bearing), and [`Error::MetadataTypeMismatch`] for a setting of the
/// wrong type.
pub fn config<'a>(doc: &impl Document<'a>) -> Result<Config<'a>, Error> {
    let arch = string(doc.get("general.architecture"))?.ok_or(Error::MissingArchitecture)?;
    if arch.is_empty() || arch.contains(&0) {
        return Err(Error::InvalidArchitecture);
    }
    Ok(Config {
        architecture: arch,
        layers: integer(scoped(doc, arch, b"block_count"))?,
        embedding: integer(scoped(doc, arch, b"embedding_length"))?,
        feed_forward: integer(scoped(doc, arch, b"feed_forward_length"))?,
        heads: integer(scoped(doc, arch, b"attention.head_count"))?,
        kv_heads: integer(scoped(doc, arch, b"attention.head_count_kv"))?,
        key_length: integer(scoped(doc, arch, b"attention.key_length"))?,
        value_length: integer(scoped(doc, arch, b"attention.value_length"))?,
        context: integer(scoped(doc, arch, b"context_length"))?,
        rope_dimensions: integer(scoped(doc, arch, b"rope.dimension_count"))?,
        rope_base: real(scoped(doc, arch, b"rope.freq_base"))?,
        rope_scaling: string(scoped(doc, arch, b"rope.scaling.type"))?,
        rope_factor: real(scoped(doc, arch, b"rope.scaling.factor"))?,
        rope_original_context: integer(scoped(doc, arch, b"rope.scaling.original_context_length"))?,
        rope_finetuned: boolean(scoped(doc, arch, b"rope.scaling.finetuned"))?,
        rms_epsilon: real(scoped(doc, arch, b"attention.layer_norm_rms_epsilon"))?,
        layer_norm_epsilon: real(scoped(doc, arch, b"attention.layer_norm_epsilon"))?,
    })
}

/// The tokenizer's settings, arrays still borrowed.
///
/// Upstream: `gguf_views.zig:69  pub const Tokenizer`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tokenizer<'a> {
    pub model: Option<&'a [u8]>,
    pub pre: Option<&'a [u8]>,
    pub tokens: Option<Array<'a>>,
    pub scores: Option<Array<'a>>,
    pub types: Option<Array<'a>>,
    pub merges: Option<Array<'a>>,
    pub bos: Option<u64>,
    pub eos: Option<u64>,
    pub add_bos: Option<bool>,
    pub add_eos: Option<bool>,
}

/// Upstream: `gguf_views.zig:81  fn array`.
fn array(v: Option<Value<'_>>, kind: Kind) -> Result<Option<Array<'_>>, Error> {
    match v {
        None => Ok(None),
        Some(Value::Array(a)) if a.kind == kind => Ok(Some(a)),
        Some(_) => Err(Error::MetadataTypeMismatch),
    }
}

/// The tokenizer's settings, refusing arrays whose lengths or ids disagree
/// with the vocabulary.
///
/// Upstream: `gguf_views.zig:86  pub fn tokenizer`.
///
/// # Errors
/// [`Error::MetadataTypeMismatch`], [`Error::TokenizerLengthMismatch`] when
/// scores or types do not match the token count, and
/// [`Error::TokenIdOutsideVocabulary`] for a BOS/EOS past it.
pub fn tokenizer<'a>(doc: &impl Document<'a>) -> Result<Tokenizer<'a>, Error> {
    let out = Tokenizer {
        model: string(doc.get("tokenizer.ggml.model"))?,
        pre: string(doc.get("tokenizer.ggml.pre"))?,
        tokens: array(doc.get("tokenizer.ggml.tokens"), Kind::String)?,
        scores: array(doc.get("tokenizer.ggml.scores"), Kind::Float32)?,
        types: array(doc.get("tokenizer.ggml.token_type"), Kind::Int32)?,
        merges: array(doc.get("tokenizer.ggml.merges"), Kind::String)?,
        bos: integer(doc.get("tokenizer.ggml.bos_token_id"))?,
        eos: integer(doc.get("tokenizer.ggml.eos_token_id"))?,
        add_bos: boolean(doc.get("tokenizer.ggml.add_bos_token"))?,
        add_eos: boolean(doc.get("tokenizer.ggml.add_eos_token"))?,
    };
    if let Some(tokens) = out.tokens {
        if let Some(a) = out.scores {
            if a.len != tokens.len {
                return Err(Error::TokenizerLengthMismatch);
            }
        }
        if let Some(a) = out.types {
            if a.len != tokens.len {
                return Err(Error::TokenizerLengthMismatch);
            }
        }
        if let Some(id) = out.bos {
            if id >= tokens.len as u64 {
                return Err(Error::TokenIdOutsideVocabulary);
            }
        }
        if let Some(id) = out.eos {
            if id >= tokens.len as u64 {
                return Err(Error::TokenIdOutsideVocabulary);
            }
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf_value::Limits;

    /// A document of borrowed entries, the shape the ported reader will hand
    /// these views.
    struct Fake<'a> {
        entries: Vec<Entry<'a>>,
    }

    impl<'a> Document<'a> for Fake<'a> {
        fn get(&self, key: &str) -> Option<Value<'a>> {
            self.entries
                .iter()
                .find(|e| e.key == key.as_bytes())
                .map(|e| e.value)
        }

        fn metadata(&self) -> &[Entry<'a>] {
            &self.entries
        }
    }

    fn fake(entries: Vec<Entry<'_>>) -> Fake<'_> {
        Fake { entries }
    }

    fn array_value<'a>(kind: Kind, len: usize) -> Value<'a> {
        Value::Array(Array {
            kind,
            len,
            bytes: &[],
            limits: Limits::default(),
        })
    }

    /// The architecture prefix scopes each setting: another architecture's
    /// key, a bare key and a longer key are all skipped, and an absent
    /// setting stays absent.
    #[test]
    fn settings_are_scoped_to_the_architecture_and_absent_ones_stay_absent() {
        let doc = fake(vec![
            Entry {
                key: b"general.architecture",
                value: Value::String(b"ling"),
            },
            Entry {
                key: b"ling.block_count",
                value: Value::Uint32(12),
            },
            Entry {
                key: b"ling.attention.head_count",
                value: Value::Uint64(8),
            },
            Entry {
                key: b"ling.rope.freq_base",
                value: Value::Float32(10_000.0),
            },
            Entry {
                key: b"ling.rope.scaling.type",
                value: Value::String(b"linear"),
            },
            Entry {
                key: b"ling.rope.scaling.finetuned",
                value: Value::Boolean(true),
            },
            Entry {
                key: b"qwen.block_count",
                value: Value::Uint32(40),
            },
            Entry {
                key: b"lingx.block_count",
                value: Value::Uint32(99),
            },
            // a longer key that merely starts with the architecture
            Entry {
                key: b"ling",
                value: Value::Uint32(3),
            },
        ]);
        let c = config(&doc).unwrap();
        assert_eq!(c.architecture, b"ling");
        assert_eq!(c.layers, Some(12));
        assert_eq!(c.heads, Some(8));
        assert_eq!(c.kv_heads, None);
        assert_eq!(c.embedding, None);
        assert_eq!(c.context, None);
        assert_eq!(c.rope_base, Some(10_000.0));
        assert_eq!(c.rope_scaling, Some(&b"linear"[..]));
        assert_eq!(c.rope_finetuned, Some(true));
        assert_eq!(
            scoped(&doc, b"ling", b"block_count"),
            Some(Value::Uint32(12))
        );
        assert_eq!(scoped(&doc, b"ling", b"nope"), None);
    }

    /// A missing or invalid architecture is refused by name, and a
    /// non-integer or non-string setting is a mismatch.
    #[test]
    fn a_missing_or_invalid_architecture_and_a_wrong_type_are_refused() {
        assert_eq!(
            config(&fake(vec![])).unwrap_err(),
            Error::MissingArchitecture
        );
        assert_eq!(
            config(&fake(vec![Entry {
                key: b"general.architecture",
                value: Value::String(b""),
            }]))
            .unwrap_err(),
            Error::InvalidArchitecture
        );
        assert_eq!(
            config(&fake(vec![Entry {
                key: b"general.architecture",
                value: Value::String(b"li\0ng"),
            }]))
            .unwrap_err(),
            Error::InvalidArchitecture
        );
        assert_eq!(
            config(&fake(vec![
                Entry {
                    key: b"general.architecture",
                    value: Value::String(b"ling")
                },
                Entry {
                    key: b"ling.block_count",
                    value: Value::Float32(12.0)
                },
            ]))
            .unwrap_err(),
            Error::MetadataTypeMismatch
        );
        assert_eq!(
            config(&fake(vec![Entry {
                key: b"general.architecture",
                value: Value::Uint32(1)
            },]))
            .unwrap_err(),
            Error::MetadataTypeMismatch
        );
    }

    /// Scores and types must match the vocabulary, BOS/EOS must stay inside
    /// it, and a missing tokenizer is all absent.
    #[test]
    fn tokenizer_arrays_and_ids_must_agree_with_the_vocabulary() {
        let tokens = || Entry {
            key: b"tokenizer.ggml.tokens",
            value: array_value(Kind::String, 4),
        };
        let empty = tokenizer(&fake(vec![])).unwrap();
        assert_eq!(empty.tokens, None);
        assert_eq!(empty.bos, None);
        assert_eq!(empty.add_bos, None);

        let ok = tokenizer(&fake(vec![
            tokens(),
            Entry {
                key: b"tokenizer.ggml.scores",
                value: array_value(Kind::Float32, 4),
            },
            Entry {
                key: b"tokenizer.ggml.token_type",
                value: array_value(Kind::Int32, 4),
            },
            Entry {
                key: b"tokenizer.ggml.bos_token_id",
                value: Value::Uint32(1),
            },
            Entry {
                key: b"tokenizer.ggml.eos_token_id",
                value: Value::Uint32(3),
            },
        ]))
        .unwrap();
        assert_eq!(ok.bos, Some(1));
        assert_eq!(ok.eos, Some(3));

        assert_eq!(
            tokenizer(&fake(vec![
                tokens(),
                Entry {
                    key: b"tokenizer.ggml.scores",
                    value: array_value(Kind::Float32, 3)
                },
            ]))
            .unwrap_err(),
            Error::TokenizerLengthMismatch
        );
        assert_eq!(
            tokenizer(&fake(vec![
                tokens(),
                Entry {
                    key: b"tokenizer.ggml.token_type",
                    value: array_value(Kind::Int32, 5)
                },
            ]))
            .unwrap_err(),
            Error::TokenizerLengthMismatch
        );
        assert_eq!(
            tokenizer(&fake(vec![
                tokens(),
                Entry {
                    key: b"tokenizer.ggml.bos_token_id",
                    value: Value::Uint32(4)
                },
            ]))
            .unwrap_err(),
            Error::TokenIdOutsideVocabulary
        );
        assert_eq!(
            tokenizer(&fake(vec![
                tokens(),
                Entry {
                    key: b"tokenizer.ggml.eos_token_id",
                    value: Value::Uint64(1 << 40)
                },
            ]))
            .unwrap_err(),
            Error::TokenIdOutsideVocabulary
        );
        // a scores array of the wrong element kind is a type mismatch, not a
        // length mismatch
        assert_eq!(
            tokenizer(&fake(vec![
                tokens(),
                Entry {
                    key: b"tokenizer.ggml.scores",
                    value: array_value(Kind::Float64, 4)
                },
            ]))
            .unwrap_err(),
            Error::MetadataTypeMismatch
        );
    }
}
