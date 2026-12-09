//! Per-module MLX widths: one module under any key spelling, its own width
//! or a refusal, never a guess from shapes.
//!
//! Port of `zig/src/families/flashnext/widths.zig` (the table half: init,
//! uniform, of, reads, shaped, and the Config-table `quantization` helper,
//! whose table is an explicit parameter here because the port's config owns
//! no aliasable widths pointer).

use crate::affine;
use crate::config::Config;
use std::collections::HashSet;
use tensorfold_core::quant::types::Sources;
use tensorfold_core::quant::{keys, mlx_widths};
use tensorfold_safetensors::HeaderEntry as Entry;

/// The widths the device kernels read: MLX affine 2, 3, 4, 5, 6 or 8 bits in
/// groups of 32, 64 or 128 (widths.zig:12 launched).
pub fn launched(w: mlx_widths::Width) -> bool {
    mlx_widths::BIT_WIDTHS.contains(&w.bits) && mlx_widths::GROUPS.contains(&w.group)
}

/// The width table's refusals (widths.zig's init).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    ConflictingAffineAlias,
    UnsupportedAffineMode,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::ConflictingAffineAlias => "ConflictingAffineAlias",
            Error::UnsupportedAffineMode => "UnsupportedAffineMode",
        })
    }
}

impl std::error::Error for Error {}

/// Why a stored matrix was refused against its module's width
/// (widths.zig:74 shaped).
#[derive(Debug, PartialEq)]
pub enum ShapedError {
    UnsupportedQuantization,
    UnquantizedAffineTensor,
    Spec(affine::Error),
    Metadata(affine::MetadataError),
}

impl std::fmt::Display for ShapedError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ShapedError::UnsupportedQuantization => f.write_str("UnsupportedQuantization"),
            ShapedError::UnquantizedAffineTensor => f.write_str("UnquantizedAffineTensor"),
            ShapedError::Spec(e) => e.fmt(f),
            ShapedError::Metadata(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for ShapedError {}

impl From<mlx_widths::WidthError> for ShapedError {
    fn from(_: mlx_widths::WidthError) -> Self {
        ShapedError::UnsupportedQuantization
    }
}

impl From<affine::Error> for ShapedError {
    fn from(e: affine::Error) -> Self {
        ShapedError::Spec(e)
    }
}

impl From<affine::MetadataError> for ShapedError {
    fn from(e: affine::MetadataError) -> Self {
        ShapedError::Metadata(e)
    }
}

/// Why the width lookup refused (widths.zig:81 quantization).
#[derive(Debug, PartialEq)]
pub enum QuantizationError {
    Width(mlx_widths::WidthError),
    Spec(affine::Error),
    Config(crate::config::Error),
}

impl std::fmt::Display for QuantizationError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            QuantizationError::Width(e) => e.fmt(f),
            QuantizationError::Spec(e) => e.fmt(f),
            QuantizationError::Config(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for QuantizationError {}

impl From<mlx_widths::WidthError> for QuantizationError {
    fn from(e: mlx_widths::WidthError) -> Self {
        QuantizationError::Width(e)
    }
}

impl From<affine::Error> for QuantizationError {
    fn from(e: affine::Error) -> Self {
        QuantizationError::Spec(e)
    }
}

impl From<crate::config::Error> for QuantizationError {
    fn from(e: crate::config::Error) -> Self {
        QuantizationError::Config(e)
    }
}

/// A module's width: the reader's table when `widths` is given, else the
/// config's own entries under core's keys (widths.zig:81 quantization).
///
/// # Errors
/// The table's refusal of a half-declared width, an unlaunched width, or the
/// config's own declaration refusal.
pub fn quantization(
    c: &Config,
    widths: Option<&Widths>,
    path: &str,
) -> Result<Option<affine::Spec>, QuantizationError> {
    if let Some(w) = widths {
        let Some(width) = w.of(path)? else {
            return Ok(None);
        };
        return Ok(Some(affine::Spec::init(
            width.bits as usize,
            width.group as usize,
        )?));
    }
    Ok(c.quantization(path)?)
}

/// A safetensors entry as the affine reader sees it (the port's `Header`).
fn header(entry: &Entry) -> affine::Header<'_> {
    affine::Header {
        dtype: entry.dtype,
        shape: &entry.shape,
        bytes: entry.end - entry.start,
    }
}

/// The config's widths: the MLX table plus the modules it declares
/// unquantized (widths.zig:19 Widths).
pub struct Widths {
    /// Overrides by config key and by canonical module; none is a width core
    /// refuses (no guessing).
    pub q: mlx_widths::Config,
    /// Modules the config declares unquantized (`false` or `{}`).
    pub plain: HashSet<String>,
}

impl Widths {
    /// The widths of `c`'s own config and quantization table
    /// (widths.zig:24 init; the arena allocator is Rust's own).
    ///
    /// # Errors
    /// [`Error::UnsupportedAffineMode`] when the table is not MLX affine,
    /// [`Error::ConflictingAffineAlias`] when two spellings of one module
    /// disagree (or a plain declaration contradicts a width).
    pub fn init(c: &Config) -> Result<Widths, Error> {
        let root = c.parsed.as_object().cloned().unwrap_or_default();
        let q = mlx_widths::detect(&Sources {
            root,
            quantization: c.quant.clone(),
        })
        .map_err(|_| Error::ConflictingAffineAlias)?
        .ok_or(Error::UnsupportedAffineMode)?;
        let mut plain = HashSet::new();
        for (key, value) in &c.quant {
            let is_plain = match value {
                serde_json::Value::Bool(on) => !on,
                serde_json::Value::Object(o) => o.is_empty(),
                _ => continue,
            };
            let module = keys::canonical(key);
            if !is_plain {
                if plain.contains(module) {
                    return Err(Error::ConflictingAffineAlias);
                }
                continue;
            }
            if q.modules
                .get(module)
                .is_some_and(|declared| declared.is_some())
            {
                return Err(Error::ConflictingAffineAlias);
            }
            plain.insert(module.to_owned());
        }
        Ok(Widths { q, plain })
    }

    /// No override at all: every quantized matrix has the global width
    /// (widths.zig:57 uniform).
    pub fn uniform(&self) -> bool {
        self.q.overrides.is_empty() && self.plain.is_empty()
    }

    /// The module's width under any spelling of its key, or none when the
    /// config declares it unquantized (widths.zig:62 of).
    ///
    /// # Errors
    /// The table's refusal of a half-declared width.
    pub fn of(&self, path: &str) -> Result<Option<mlx_widths::Width>, mlx_widths::WidthError> {
        let key = keys::canonical(path);
        if self.plain.contains(key) {
            return Ok(None);
        }
        self.q.width(key).map(Some)
    }

    /// Whether a device kernel reads `width`, for the index walk
    /// (widths.zig:69 reads).
    pub fn reads(&self, width: mlx_widths::Width) -> bool {
        launched(width)
    }

    /// The module's stored matrix checked against its own width, never one
    /// inferred from the shapes (widths.zig:74 shaped).
    ///
    /// # Errors
    /// [`ShapedError::UnquantizedAffineTensor`] for a module declared plain,
    /// [`ShapedError::UnsupportedQuantization`] for a refused width, and the
    /// affine reader's own refusals.
    pub fn shaped(
        &self,
        path: &str,
        weight: Entry,
        scales: Entry,
        biases: Entry,
    ) -> Result<affine::Shape, ShapedError> {
        let width = self.of(path)?.ok_or(ShapedError::UnquantizedAffineTensor)?;
        let spec = affine::Spec::init(width.bits as usize, width.group as usize)?;
        Ok(affine::matrix(
            header(&weight),
            header(&scales),
            header(&biases),
            spec,
        )?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The checked config fixture with `entries` spliced into its affine mode
    /// declaration (widths_test.zig:10 overridden).
    fn overridden(entries: &str) -> Vec<u8> {
        include_str!("../fixtures/config.json")
            .replace(
                "\"mode\": \"affine\"",
                &format!("\"mode\": \"affine\", {entries}"),
            )
            .into_bytes()
    }

    fn expect_width(w: &Widths, path: &str, bits: u8, group: u16) {
        let got = w.of(path).unwrap().unwrap();
        assert_eq!((got.bits, got.group), (bits, group), "{path}");
    }

    const MIXED: &str = r#""language_model.model.layers.0.self_attn.v_proj": {"bits": 8, "group_size": 64},
"model.layers.1.linear_attn.in_proj_z.weight": {"bits": 5, "group_size": 128},
"language_model.model.layers.0.mlp.gate": false,
"model.layers.2.self_attn.o_proj": {"bits": 4}"#;

    /// Upstream's first walk (widths_test.zig:28): each module resolves under
    /// either prefix, and a missing field is never filled in.
    #[test]
    fn a_mixed_override_config_resolves_each_module_under_either_prefix() {
        let bytes = overridden(MIXED);
        let c = crate::config::parse(&bytes).unwrap();
        let w = Widths::init(&c).unwrap();
        assert!(!w.uniform());
        expect_width(&w, "model.layers.0.self_attn.v_proj", 8, 64);
        expect_width(
            &w,
            "language_model.model.layers.0.self_attn.v_proj.weight",
            8,
            64,
        );
        expect_width(
            &w,
            "language_model.model.layers.1.linear_attn.in_proj_z",
            5,
            128,
        );
        expect_width(
            &w,
            "language_model.model.layers.1.linear_attn.in_proj_qkv",
            6,
            32,
        );
        assert_eq!(w.of("model.layers.0.mlp.gate").unwrap(), None);
        // the family's own reader fills 4-bit group 64 here; core/quant
        // refuses the half-declared width
        assert_eq!(
            w.of("language_model.model.layers.2.self_attn.o_proj"),
            Err(mlx_widths::WidthError::UnsupportedQuantization)
        );
    }

    /// Upstream's second walk (widths_test.zig:45): two spellings of one
    /// module that disagree are refused.
    #[test]
    fn two_spellings_of_one_module_that_disagree_are_refused() {
        let bytes = overridden(
            r#""language_model.model.layers.0.self_attn.v_proj": {"bits": 8, "group_size": 64},
"model.layers.0.self_attn.v_proj.weight": {"bits": 4, "group_size": 64}"#,
        );
        let c = crate::config::parse(&bytes).unwrap();
        assert_eq!(Widths::init(&c).err(), Some(Error::ConflictingAffineAlias));
    }

    fn entry(dtype: tensorfold_safetensors::DType, rows: usize, cols: usize) -> Entry {
        Entry {
            dtype,
            shape: vec![rows, cols],
            start: 0,
            end: rows * cols * dtype.size(),
        }
    }

    /// A stored [rows, k] matrix's three entries at `bits`/`group`
    /// (widths_test.zig:71 stored).
    fn stored(rows: usize, k: usize, bits: usize, group: usize) -> [Entry; 3] {
        [
            entry(tensorfold_safetensors::DType::U32, rows, k * bits / 32),
            entry(tensorfold_safetensors::DType::BF16, rows, k / group),
            entry(tensorfold_safetensors::DType::BF16, rows, k / group),
        ]
    }

    /// Upstream's third walk (widths_test.zig:71): a tensor packed at its
    /// override width is admitted and one at a guessed width is refused.
    #[test]
    fn a_tensor_packed_at_its_override_width_is_admitted_and_a_guessed_one_refused() {
        let bytes = overridden(MIXED);
        let c = crate::config::parse(&bytes).unwrap();
        let w = Widths::init(&c).unwrap();
        // its override is spelled under language_model
        let v = "model.layers.0.self_attn.v_proj";
        let ok = stored(8, 128, 8, 64);
        let shape = w
            .shaped(v, ok[0].clone(), ok[1].clone(), ok[2].clone())
            .unwrap();
        assert_eq!(shape.k, 128);
        assert_eq!(shape.groups, 2);
        // the global width, which a prefix-blind lookup would guess
        let guessed = stored(8, 128, 6, 32);
        assert_eq!(
            w.shaped(
                v,
                guessed[0].clone(),
                guessed[1].clone(),
                guessed[2].clone()
            ),
            Err(ShapedError::Metadata(
                affine::MetadataError::InvalidAffineShape
            ))
        );
        // a module with no override is read at the global width only,
        // whatever width its shapes would fit
        assert_eq!(
            w.shaped(
                "model.layers.0.self_attn.k_proj",
                ok[0].clone(),
                ok[1].clone(),
                ok[2].clone()
            ),
            Err(ShapedError::Metadata(
                affine::MetadataError::InvalidAffineShape
            ))
        );
        let global = stored(8, 128, 6, 32);
        assert_eq!(
            w.shaped(
                "model.layers.0.mlp.gate",
                global[0].clone(),
                global[1].clone(),
                global[2].clone()
            ),
            Err(ShapedError::UnquantizedAffineTensor)
        );
    }

    /// The port's walk for the Config-table helper (upstream has none in its
    /// width test file): the table wins when given, the config answers otherwise.
    #[test]
    fn a_widths_table_overrides_the_configs_own_declaration() {
        let bytes = overridden(MIXED);
        let c = crate::config::parse(&bytes).unwrap();
        let w = Widths::init(&c).unwrap();
        assert_eq!(
            quantization(&c, Some(&w), "model.layers.0.self_attn.v_proj").unwrap(),
            Some(affine::Spec::init(8, 64).unwrap())
        );
        assert_eq!(
            quantization(&c, Some(&w), "model.layers.0.mlp.gate").unwrap(),
            None
        );
        assert_eq!(
            quantization(&c, Some(&w), "model.layers.2.self_attn.o_proj"),
            Err(QuantizationError::Width(
                mlx_widths::WidthError::UnsupportedQuantization
            ))
        );
        // without a table the config's own declaration answers
        assert!(
            quantization(&c, None, "model.layers.0.self_attn.v_proj")
                .unwrap()
                .is_some()
        );
    }
}
