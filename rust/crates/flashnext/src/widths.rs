//! Per-module MLX widths: one module under any key spelling, its own width
//! or a refusal, never a guess from shapes.
//!
//! Port of `zig/src/families/flashnext/widths.zig:1-78` (the table half:
//! init, uniform, of, reads; `shaped` and the Config-table `quantization`
//! helper wait on the affine shape reader's wiring).

use crate::config::Config;
use std::collections::HashSet;
use tensorfold_core::quant::types::Sources;
use tensorfold_core::quant::{keys, mlx_widths};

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
}
