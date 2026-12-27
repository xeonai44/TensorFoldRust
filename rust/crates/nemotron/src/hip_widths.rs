//! The width each Nemotron-H matrix is read at on HIP: config.json's
//! per-module entries, and the widths admitted.
//!
//! Port of `zig/src/families/nemotron/hip/widths.zig` (206 lines) and its
//! five tests.

use crate::config::{Config, Named, Width};
use crate::hip_tensors as tensors;

/// The MLX affine widths the HIP launches read for Nemotron-H, as the
/// registry names them.
pub const FORMATS: &[&str] = &["mlx-q4g64", "mlx-q5g64", "mlx-q6g64", "mlx-q8g64"];
/// What the refusals say Nemotron on HIP reads.
pub const SERVED_TEXT: &str = "MLX affine 4-, 5-, 6- or 8-bit matrices in groups of 64";

/// A width the HIP launches read for Nemotron-H: 4, 5, 6 or 8 bits in groups
/// of 64 (upstream `widths.zig:15  pub fn served`).
#[must_use]
pub fn served(w: Width) -> bool {
    w.group == 64 && matches!(w.bits, 4 | 5 | 6 | 8)
}

/// The width of the matrix `key` (a projection's name before `.weight`), or
/// null for a name no entry covers (upstream `widths.zig:20  pub fn of`).
#[must_use]
pub fn of(c: &Config, key: &str) -> Option<Width> {
    if key == tensors::EMBED {
        return if c.embed_bf16 { None } else { Some(c.embed_width) };
    }
    if key == tensors::LM_HEAD {
        return Some(c.head_width);
    }
    let stem = "backbone.layers.";
    let rest = key.strip_prefix(stem)?;
    let dot = rest.find('.')?;
    let i: usize = rest[..dot].parse().ok()?;
    if i >= c.layers || !rest[dot..].starts_with(".mixer.") {
        return None;
    }
    let leaf = &rest[dot + ".mixer.".len()..];
    for (j, m) in crate::config::members(c.kinds[i]).iter().enumerate() {
        if *m == leaf {
            return Some(c.widths[i][j]);
        }
    }
    None
}

/// The first matrix at a width the launches do not read, else null
/// (upstream `widths.zig:37  pub fn unserved`).
#[must_use]
pub fn unserved(c: &Config) -> Option<Named> {
    if !c.embed_bf16 && !served(c.embed_width) {
        return Some(Named {
            name: tensors::EMBED.to_string(),
            width: c.embed_width,
        });
    }
    for i in 0..c.layers {
        for (j, m) in crate::config::members(c.kinds[i]).iter().enumerate() {
            if !served(c.widths[i][j]) {
                return Some(Named {
                    name: format!("backbone.layers.{i}.mixer.{m}"),
                    width: c.widths[i][j],
                });
            }
        }
    }
    if !served(c.head_width) {
        return Some(Named {
            name: tensors::LM_HEAD.to_string(),
            width: c.head_width,
        });
    }
    None
}

/// A short label of the widths held, as `mlx-q4g64`,
/// `mlx-q4g64+q5g64+q8g64` for a mix, `+bf16-embed` for a bf16 table
/// (upstream `widths.zig:47  pub fn label`).
#[must_use]
pub fn label(c: &Config) -> String {
    let mut seen = [false; 9];
    if !c.embed_bf16 {
        seen[usize::from(c.embed_width.bits.min(8))] = true;
    }
    seen[usize::from(c.head_width.bits.min(8))] = true;
    for i in 0..c.layers {
        for j in 0..crate::config::members(c.kinds[i]).len() {
            seen[usize::from(c.widths[i][j].bits.min(8))] = true;
        }
    }
    let mut out = String::new();
    let mut first = true;
    for (bits, on) in seen.iter().enumerate() {
        if *on {
            out.push_str(if first { "mlx-" } else { "+" });
            out.push_str(&format!("q{bits}g64"));
            first = false;
        }
    }
    if c.embed_bf16 {
        out.push_str("+bf16-embed");
    }
    out
}

/// Why an MTP head width or header was refused.
#[derive(Debug)]
pub enum WidthError {
    BadHeadWidth,
    BadHeader,
    Io(std::io::Error),
}

impl std::fmt::Display for WidthError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            WidthError::BadHeadWidth => f.write_str("BadHeadWidth"),
            WidthError::BadHeader => f.write_str("BadHeader"),
            WidthError::Io(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for WidthError {}

/// The MTP head file's width from its `__metadata__` quantization text (null:
/// the stock head, 4-bit in groups of 64) (upstream `widths.zig:69  pub fn headOf`).
///
/// # Errors
/// [`WidthError::BadHeadWidth`] for text that is not an affine width.
pub fn head_of(quantization: Option<&str>) -> Result<Width, WidthError> {
    let Some(text) = quantization else {
        return Ok(Width::default());
    };
    let doc: serde_json::Value =
        serde_json::from_str(text).map_err(|_| WidthError::BadHeadWidth)?;
    let o = doc.as_object().ok_or(WidthError::BadHeadWidth)?;
    let bits = o.get("bits").and_then(|v| v.as_i64()).ok_or(WidthError::BadHeadWidth)?;
    let group = o
        .get("group_size")
        .and_then(|v| v.as_i64())
        .ok_or(WidthError::BadHeadWidth)?;
    if let Some(m) = o.get("mode") {
        if m.as_str() != Some("affine") {
            return Err(WidthError::BadHeadWidth);
        }
    }
    let bits = u8::try_from(bits).map_err(|_| WidthError::BadHeadWidth)?;
    let group = u16::try_from(group).map_err(|_| WidthError::BadHeadWidth)?;
    Ok(Width { bits, group })
}

/// The `__metadata__` quantization text of the safetensors file at `path`, or
/// null when it states none (upstream `widths.zig:87  pub fn headQuantization`).
///
/// # Errors
/// [`WidthError::BadHeader`] or [`WidthError::Io`] on an unreadable header.
pub fn head_quantization(path: &std::path::Path) -> Result<Option<String>, WidthError> {
    use std::io::{Read, Seek, SeekFrom};
    let mut f = std::fs::File::open(path).map_err(WidthError::Io)?;
    let mut lead = [0u8; 8];
    if f.read_exact(&mut lead).is_err() {
        return Err(WidthError::BadHeader);
    }
    let n = u64::from_le_bytes(lead);
    if n > 1 << 26 {
        return Err(WidthError::BadHeader);
    }
    let mut text = vec![0u8; n as usize];
    f.seek(SeekFrom::Start(8)).map_err(WidthError::Io)?;
    if f.read_exact(&mut text).is_err() {
        return Err(WidthError::BadHeader);
    }
    let text = String::from_utf8(text).map_err(|_| WidthError::BadHeader)?;
    metadata_quantization(&text)
}

/// `__metadata__.quantization` of a safetensors header's JSON, or null
/// (upstream `widths.zig:102  pub fn metadataQuantization`).
///
/// # Errors
/// [`WidthError::BadHeader`] when the header is not a JSON object.
pub fn metadata_quantization(header: &str) -> Result<Option<String>, WidthError> {
    let doc: serde_json::Value =
        serde_json::from_str(header).map_err(|_| WidthError::BadHeader)?;
    let o = doc.as_object().ok_or(WidthError::BadHeader)?;
    let Some(meta) = o.get("__metadata__").and_then(|v| v.as_object()) else {
        return Ok(None);
    };
    Ok(meta.get("quantization").and_then(|q| q.as_str()).map(str::to_string))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::Why;

    const STOCK: &[u8] = include_bytes!("../fixtures/config.json");

    fn parsed(text: &[u8]) -> Config {
        let mut why = Why::default();
        crate::config::parse(text, &mut why).expect("config parses")
    }

    /// Mirrors `widths.zig:117` test "a mixed-width table resolves each matrix to its own entry, the rest to the checkpoint's width".
    #[test]
    fn mixed_width_table_resolves_each_matrix() {
        let stock = std::str::from_utf8(STOCK).unwrap();
        let mixed = stock.replacen(
            "\"group_size\": 64,",
            "\"group_size\": 64, \"backbone.embeddings\": {\"bits\": 8, \"group_size\": 64}, \"lm_head\": {\"bits\": 8, \"group_size\": 64}, \"backbone.layers.0.mixer.in_proj\": {\"bits\": 5, \"group_size\": 64}, \"backbone.layers.0.mixer.out_proj\": {\"bits\": 6, \"group_size\": 64}, \"backbone.layers.1.mixer.shared_experts.up_proj\": {\"bits\": 8, \"group_size\": 64},",
            1,
        );
        assert_ne!(mixed, stock);
        let c = parsed(mixed.as_bytes());
        assert_eq!(Width { bits: 8, group: 64 }, of(&c, "backbone.embeddings").unwrap());
        assert_eq!(Width { bits: 8, group: 64 }, of(&c, "lm_head").unwrap());
        assert_eq!(Width { bits: 5, group: 64 }, of(&c, "backbone.layers.0.mixer.in_proj").unwrap());
        assert_eq!(Width { bits: 6, group: 64 }, of(&c, "backbone.layers.0.mixer.out_proj").unwrap());
        assert_eq!(
            Width { bits: 8, group: 64 },
            of(&c, "backbone.layers.1.mixer.shared_experts.up_proj").unwrap()
        );
        assert_eq!(
            Width { bits: 4, group: 64 },
            of(&c, "backbone.layers.1.mixer.shared_experts.down_proj").unwrap()
        );
        assert_eq!(Width { bits: 4, group: 64 }, of(&c, "backbone.layers.1.mixer.switch_mlp.fc1").unwrap());
        assert_eq!(Width { bits: 4, group: 64 }, of(&c, "backbone.layers.2.mixer.in_proj").unwrap());
        assert_eq!(None, of(&c, "backbone.layers.1.mixer.gate"));
        assert_eq!(None, of(&c, "backbone.layers.0.mixer.q_proj"));
        assert_eq!(None, of(&c, "backbone.layers.99.mixer.in_proj"));
        assert_eq!(None, unserved(&c));
        assert_eq!("mlx-q4g64+q5g64+q6g64+q8g64", label(&c));
    }

    /// Mirrors `widths.zig:143` test "the stock 4-bit checkpoint reads every matrix at 4-bit in groups of 64, as before".
    #[test]
    fn stock_checkpoint_reads_every_matrix_at_4_bit() {
        let c = parsed(STOCK);
        assert_eq!("mlx-q4g64", label(&c));
        assert_eq!(Width::default(), of(&c, "lm_head").unwrap());
        assert_eq!(Width::default(), of(&c, "backbone.embeddings").unwrap());
        for i in 0..c.layers {
            for m in crate::config::members(c.kinds[i]) {
                let key = format!("backbone.layers.{i}.mixer.{m}");
                assert_eq!(Width { bits: 4, group: 64 }, of(&c, &key).unwrap());
            }
        }
    }

    /// Mirrors `widths.zig:154` test "a width the launches do not read is named, the first one found".
    #[test]
    fn unserved_width_named_first() {
        let stock = std::str::from_utf8(STOCK).unwrap();
        let three = stock.replacen(
            "\"group_size\": 64,",
            "\"group_size\": 64, \"backbone.layers.5.mixer.q_proj\": {\"bits\": 3, \"group_size\": 64},",
            1,
        );
        let c = parsed(three.as_bytes());
        let n = unserved(&c).unwrap();
        assert_eq!("backbone.layers.5.mixer.q_proj", n.name);
        assert_eq!(3, n.width.bits);
    }

    /// Mirrors `widths.zig:165` test "a bf16 token table has no width: its matrix is unnamed, never unserved, and its label says so".
    #[test]
    fn bf16_token_table_has_no_width() {
        let mut c = parsed(STOCK);
        c.embed_bf16 = true;
        c.embed_width = Width { bits: 3, group: 64 };
        assert_eq!(None, of(&c, "backbone.embeddings"));
        assert_eq!(None, unserved(&c));
        assert_eq!("mlx-q4g64+bf16-embed", label(&c));
    }

    /// Mirrors `widths.zig:175` test "the MTP head's width comes from its own metadata, the stock 4/64 when it states none".
    #[test]
    fn mtp_head_width_from_metadata() {
        assert_eq!(Width { bits: 4, group: 64 }, head_of(None).unwrap());
        assert_eq!(
            Width { bits: 4, group: 64 },
            head_of(Some("{\"group_size\": 64, \"bits\": 4}")).unwrap()
        );
        assert_eq!(
            Width { bits: 8, group: 32 },
            head_of(Some("{\"group_size\": 32, \"bits\": 8}")).unwrap()
        );
        assert!(matches!(
            head_of(Some("{\"bits\": 4}")),
            Err(WidthError::BadHeadWidth)
        ));
        assert!(matches!(
            head_of(Some("{\"bits\": 4, \"group_size\": 64, \"mode\": \"mxfp4\"}")),
            Err(WidthError::BadHeadWidth)
        ));
        let header = "{\"__metadata__\": {\"format\": \"tensorfold-nemotron-mtp\", \"quantization\": \"{\\\"group_size\\\": 64, \\\"bits\\\": 4}\"}, \"a\": {}}";
        let q = metadata_quantization(header).unwrap().unwrap();
        assert_eq!(Width { bits: 4, group: 64 }, head_of(Some(&q)).unwrap());
        assert_eq!(None, metadata_quantization("{\"a\": {}}").unwrap());
    }
}
