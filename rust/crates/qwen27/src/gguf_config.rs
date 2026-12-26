//! Qwen35 GGUF metadata maps to the dense family's configuration;
//! unrecognized computation settings refuse by key.
//!
//! Port of `zig/src/families/qwen27/gguf_config.zig` (96 lines).

use tensorfold_core::gguf::{self, MetadataKind, Value};

use crate::config::{self, Config, Kind};
use crate::geometry;

/// Why the metadata refused, with upstream's fixed 256-byte message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Problem {
    bytes: [u8; 256],
    len: usize,
}

impl Default for Problem {
    fn default() -> Problem {
        Problem {
            bytes: [0u8; 256],
            len: 0,
        }
    }
}

impl Problem {
    #[must_use]
    pub fn message(&self) -> &str {
        std::str::from_utf8(&self.bytes[..self.len]).unwrap_or("")
    }

    /// Record one message, truncating the format like upstream's `bufPrint`
    /// catch arm (gguf_config.zig:11 `fail`).
    pub fn fail<T>(&mut self, text: String) -> Result<T, Error> {
        let fallback = "Qwen27 GGUF: invalid setting";
        let bytes = if text.len() <= self.bytes.len() {
            text.as_bytes()
        } else {
            fallback.as_bytes()
        };
        self.bytes[..bytes.len()].copy_from_slice(bytes);
        self.len = bytes.len();
        Err(Error::UnsupportedQwenGguf)
    }
}

/// The metadata refusal (gguf_config.zig:10).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    UnsupportedQwenGguf,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("UnsupportedQwenGguf")
    }
}

impl std::error::Error for Error {}

/// The only accepted computation keys under the architecture prefix
/// (gguf_config.zig:19 `fields`).
pub const FIELDS: [&str; 19] = [
    "block_count",
    "context_length",
    "embedding_length",
    "feed_forward_length",
    "attention.head_count",
    "attention.head_count_kv",
    "attention.key_length",
    "attention.value_length",
    "rope.dimension_count",
    "rope.freq_base",
    "rope.dimension_sections",
    "attention.layer_norm_rms_epsilon",
    "ssm.conv_kernel",
    "ssm.state_size",
    "ssm.group_count",
    "ssm.time_step_rank",
    "ssm.inner_size",
    "attention.recurrent_layers",
    "full_attention_interval",
];

fn value<'a>(
    doc: &gguf::Document<'a>,
    arch: &[u8],
    key: &str,
    p: &mut Problem,
) -> Result<Value<'a>, Error> {
    match gguf::views::scoped(doc, arch, key.as_bytes()) {
        Some(v) => Ok(v),
        None => {
            let text = String::from_utf8_lossy(arch);
            p.fail(format!("{text}.{key}: missing"))
        }
    }
}

fn uint(doc: &gguf::Document<'_>, arch: &[u8], key: &str, p: &mut Problem) -> Result<usize, Error> {
    let v = value(doc, arch, key, p)?;
    let text = String::from_utf8_lossy(arch);
    let Some(n) = v.unsigned().ok() else {
        return p.fail(format!("{text}.{key}: expected positive integer"));
    };
    if n == 0 || n > u32::MAX as u64 {
        return p.fail(format!("{text}.{key}: value {n} is out of range"));
    }
    Ok(n as usize)
}

fn real(doc: &gguf::Document<'_>, arch: &[u8], key: &str, p: &mut Problem) -> Result<f64, Error> {
    let v = value(doc, arch, key, p)?;
    let text = String::from_utf8_lossy(arch);
    let Some(x) = v.float().ok() else {
        return p.fail(format!("{text}.{key}: expected float"));
    };
    if !x.is_finite() || x <= 0.0 {
        return p.fail(format!("{text}.{key}: expected positive finite float"));
    }
    Ok(x)
}

/// The dense config from a qwen35 GGUF document (gguf_config.zig:37 `parse`).
///
/// # Errors
/// [`Error::UnsupportedQwenGguf`] with [`Problem::message`] naming the key
/// or tensor that refused.
pub fn parse(doc: &gguf::Document<'_>, p: &mut Problem) -> Result<Config, Error> {
    let Some(architecture) = doc.get(b"general.architecture") else {
        return p.fail("general.architecture: missing".to_owned());
    };
    let Value::String(arch) = architecture else {
        return p.fail("general.architecture: expected string".to_owned());
    };
    if arch != b"qwen35" {
        let text = String::from_utf8_lossy(arch);
        return p.fail(format!("general.architecture: unsupported {text}"));
    }
    let arch_text = String::from_utf8_lossy(arch);
    for entry in &doc.metadata {
        if !entry.key.starts_with(arch) || entry.key.len() <= arch.len() || entry.key[arch.len()] != b'.'
        {
            continue;
        }
        let suffix = &entry.key[arch.len() + 1..];
        if !FIELDS.iter().any(|field| field.as_bytes() == suffix) {
            let key = String::from_utf8_lossy(entry.key);
            return p.fail(format!("{key}: unsupported metadata key"));
        }
    }
    for key in [
        "block_count",
        "context_length",
        "embedding_length",
        "feed_forward_length",
        "attention.head_count",
        "attention.head_count_kv",
        "attention.key_length",
        "attention.value_length",
        "rope.dimension_count",
    ] {
        let _ = uint(doc, arch, key, p)?;
    }
    let _ = real(doc, arch, "rope.freq_base", p)?;
    let _ = real(doc, arch, "attention.layer_norm_rms_epsilon", p)?;
    let view = match doc.config() {
        Ok(v) => v,
        Err(e) => return p.fail(format!("{arch_text}: {}", view_error_name(e))),
    };
    let tok = match doc.tokenizer() {
        Ok(t) => t,
        Err(e) => {
            return p.fail(format!("tokenizer.ggml: {}", view_error_name(e)));
        }
    };
    let Some(tokens) = tok.tokens else {
        return p.fail("tokenizer.ggml.tokens: missing".to_owned());
    };
    let Some(end) = tok.eos else {
        return p.fail("tokenizer.ggml.eos_token_id: missing".to_owned());
    };
    if tokens.len == 0 || tokens.len > u32::MAX as usize {
        return p.fail("tokenizer.ggml.tokens: invalid vocabulary".to_owned());
    }
    let vh = uint(doc, arch, "ssm.time_step_rank", p)?;
    let inner = uint(doc, arch, "ssm.inner_size", p)?;
    if inner % vh != 0 {
        return p.fail(format!(
            "{arch_text}.ssm.inner_size: not divisible by time_step_rank"
        ));
    }
    if view.key_length != view.value_length {
        return p.fail(format!(
            "{arch_text}.attention.value_length: differs from key_length"
        ));
    }
    let (Some(embedding), Some(feed_forward), Some(layers), Some(heads), Some(kv_heads), Some(key_length), Some(rms_epsilon), Some(rope_dimensions), Some(rope_base), Some(context)) = (
        view.embedding,
        view.feed_forward,
        view.layers,
        view.heads,
        view.kv_heads,
        view.key_length,
        view.rms_epsilon,
        view.rope_dimensions,
        view.rope_base,
        view.context,
    ) else {
        return p.fail(format!("{arch_text}: missing shape view field"));
    };
    let mut c = Config {
        hidden: embedding as usize,
        intermediate: feed_forward as usize,
        layers: layers as usize,
        vocab: tokens.len,
        heads: heads as usize,
        kv_heads: kv_heads as usize,
        head_dim: key_length as usize,
        k_heads: uint(doc, arch, "ssm.group_count", p)?,
        v_heads: vh,
        dk: uint(doc, arch, "ssm.state_size", p)?,
        dv: inner / vh,
        conv_kernel: uint(doc, arch, "ssm.conv_kernel", p)?,
        eps: rms_epsilon as f32,
        rope_dims: rope_dimensions as usize,
        rope_theta: rope_base,
        max_position: context as usize,
        kinds: vec![Kind::Linear; config::MAX_LAYERS],
        eos: vec![end as u32],
        ..Config::default()
    };
    if c.layers > config::MAX_LAYERS {
        return p.fail(format!(
            "{arch_text}.block_count: exceeds {}",
            config::MAX_LAYERS
        ));
    }
    if !c.eps.is_finite() || c.eps <= 0.0 {
        return p.fail(format!(
            "{arch_text}.attention.layer_norm_rms_epsilon: not representable"
        ));
    }
    if let Some(v) = gguf::views::scoped(doc, arch, b"rope.dimension_sections") {
        let Value::Array(a) = v else {
            return p.fail(format!(
                "{arch_text}.rope.dimension_sections: expected four integers"
            ));
        };
        if a.len != 4 {
            return p.fail(format!(
                "{arch_text}.rope.dimension_sections: expected four integers"
            ));
        }
        let mut it = a.iter();
        for i in 0..4 {
            let Some(x) = it.next().ok().flatten() else {
                return p.fail(format!(
                    "{arch_text}.rope.dimension_sections: expected integers"
                ));
            };
            let Some(x) = x.unsigned().ok() else {
                return p.fail(format!(
                    "{arch_text}.rope.dimension_sections: expected integers"
                ));
            };
            if x > c.rope_dims as u64 || (i == 3 && x != 0) {
                return p.fail(format!(
                    "{arch_text}.rope.dimension_sections: unsupported value {x}"
                ));
            }
            if i < 3 {
                c.mrope_section[i] = x as usize;
            }
        }
    }
    if c.mrope_section[0] + c.mrope_section[1] + c.mrope_section[2] != c.rope_dims / 2 {
        return p.fail(format!(
            "{arch_text}.rope.dimension_sections: wrong total"
        ));
    }
    let mut interval: Option<usize> = None;
    if gguf::views::scoped(doc, arch, b"full_attention_interval").is_some() {
        interval = Some(uint(doc, arch, "full_attention_interval", p)?);
    }
    if let Some(v) = gguf::views::scoped(doc, arch, b"attention.recurrent_layers") {
        let Value::Array(a) = v else {
            return p.fail(format!(
                "{arch_text}.attention.recurrent_layers: expected block_count booleans"
            ));
        };
        if a.kind != MetadataKind::Boolean || a.len != c.layers {
            return p.fail(format!(
                "{arch_text}.attention.recurrent_layers: expected block_count booleans"
            ));
        }
        let mut it = a.iter();
        for i in 0..c.layers {
            let Some(Value::Boolean(recurrent)) = it.next().ok().flatten() else {
                return p.fail(format!(
                    "{arch_text}.attention.recurrent_layers: expected block_count booleans"
                ));
            };
            let kind = if recurrent { Kind::Linear } else { Kind::Attention };
            c.kinds[i] = kind;
            if let Some(n) = interval {
                if (kind == Kind::Attention) != ((i + 1) % n == 0) {
                    return p.fail(format!(
                        "{arch_text}.attention.recurrent_layers: conflicts with full_attention_interval at {i}"
                    ));
                }
            }
        }
    } else {
        let Some(n) = interval else {
            return p.fail(format!(
                "{arch_text}.full_attention_interval: missing layer pattern"
            ));
        };
        for i in 0..c.layers {
            c.kinds[i] = if (i + 1) % n == 0 {
                Kind::Attention
            } else {
                Kind::Linear
            };
        }
    }
    for (field, actual, want) in [
        ("attention.key_length", c.head_dim, 256usize),
        ("ssm.state_size", c.dk, 128),
        ("ssm.inner_size / time_step_rank", c.dv, 128),
        ("ssm.conv_kernel", c.conv_kernel, 4),
        ("rope.dimension_count", c.rope_dims, 64),
    ] {
        if actual != want {
            return p.fail(format!(
                "{arch_text}.{field}: unsupported value {actual}"
            ));
        }
    }
    if let Err(e) = geometry::supported(&c) {
        return p.fail(format!(
            "{arch_text}: {e} (head dimensions, projection tiles or layer pattern)"
        ));
    }
    Ok(c)
}

fn view_error_name(e: gguf::views::Error) -> &'static str {
    match e {
        gguf::views::Error::MissingArchitecture => "MissingArchitecture",
        gguf::views::Error::InvalidArchitecture => "InvalidArchitecture",
        gguf::views::Error::MetadataTypeMismatch => "MetadataTypeMismatch",
        gguf::views::Error::TokenizerLengthMismatch => "TokenizerLengthMismatch",
        gguf::views::Error::TokenIdOutsideVocabulary => "TokenIdOutsideVocabulary",
    }
}
