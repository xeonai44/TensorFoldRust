//! Host selection of GLM's routed NVFP4 expert kernels and plan sizing.
//!
//! Port of the host-visible half of `zig/src/families/glm/cuda_experts.zig`:
//! the tiling constants (:8-11), `wantsBlock32` (:47), `maxItems` (:12, from
//! `cuda/grouped.zig:15`), `promptTile` (:123, from `cuda/experts.zig`) and
//! `wideExpertTile` (:143), plus the three inline walks (:100, :117, :135).
//! `Kernels.load`/`unload`, `route`, `run` and `runPair` drive CUDA modules
//! and streams and remain unported device gaps.

use tensorfold_core::environment;
use tensorfold_core::environment_read;
use tensorfold_core::modelopt::{self, Recipe, Why};

/// Pairs a decode plan item holds (`cuda_experts.zig:8  tile`).
pub const TILE: usize = 16;
/// Pairs a prompt plan item holds (`cuda_experts.zig:10  staged_tile`).
pub const STAGED_TILE: usize = 64;
/// Pairs a paired prompt item holds (`cuda_experts.zig:11  pair_tile`).
pub const PAIR_TILE: usize = 128;

/// The code values a block-32 `csf0_v1` module is read as. Labelled
/// adaptation: upstream's `cuda.experts32.Values` lives in the device CUDA
/// crate, which is not a dependency of this host crate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Values {
    E2m1,
    Nz5,
}

/// Why the block-32 selection refused (`cuda_experts.zig`'s error set).
#[derive(Debug, PartialEq, Eq)]
pub enum Error {
    UnsupportedQuant,
    Modelopt(modelopt::Error),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::UnsupportedQuant => f.write_str("UnsupportedQuant"),
            Error::Modelopt(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for Error {}

impl From<modelopt::Error> for Error {
    fn from(e: modelopt::Error) -> Error {
        Error::Modelopt(e)
    }
}

/// The values `config.json`'s `csf0_v1` modules read their codes as, E2M1's
/// or NVFP4_NZ5's; none when it declares none.
///
/// Upstream: `cuda_experts.zig:47  pub fn wantsBlock32`.
///
/// # Errors
/// The admission's refusal, or [`Error::UnsupportedQuant`] when both E2M1's
/// and NVFP4_NZ5's `csf0_v1` modules appear (formats admission names it).
pub fn wants_block32(config_json: &str) -> Result<Option<Values>, Error> {
    let mut why = Why::default();
    let recipes = modelopt::admit_recipes(config_json, &mut why)?;
    let e2m1 = recipes.has(Recipe::Nvfp4Csf0);
    if e2m1 && recipes.has(Recipe::Nvfp4Nz5) {
        return Err(Error::UnsupportedQuant);
    }
    Ok(if recipes.has(Recipe::Nvfp4Nz5) {
        Some(Values::Nz5)
    } else if e2m1 {
        Some(Values::E2m1)
    } else {
        None
    })
}

/// An item per used expert plus one per `tile` pairs past its first.
///
/// Upstream: `cuda_experts.zig:12  pub const maxItems = cuda.grouped.maxItems`
/// (`cuda/grouped.zig:15`); kept local because the host crate does not depend
/// on the device CUDA crate.
#[must_use]
pub fn max_items(pairs: usize, experts: usize, tile: usize) -> usize {
    pairs.min(experts) + pairs / tile
}

/// Pairs a prompt item holds (`cuda_experts.zig:138`, `cuda/experts.zig:123
/// promptTile`): 64 for every format.
#[must_use]
pub const fn prompt_tile() -> usize {
    STAGED_TILE
}

/// TF_GLM_WIDE_EXPERT_TILE as the startup reader parses it.
///
/// Upstream: `cuda_experts.zig:143  pub fn wideExpertTile`.
///
/// # Errors
/// The environment row's refusal.
pub fn wide_expert_tile() -> Result<bool, environment::Error> {
    wide_expert_tile_with(environment_read::raw_text("TF_GLM_WIDE_EXPERT_TILE").as_deref())
}

/// The injectable form of [`wide_expert_tile`].
pub fn wide_expert_tile_with(raw: Option<&str>) -> Result<bool, environment::Error> {
    environment_read::value("TF_GLM_WIDE_EXPERT_TILE", raw, false)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cuda_formats;

    /// Mirrors `cuda_experts.zig:100`: block 32's kernels are wanted for a
    /// `csf0_v1` module alone, not for block 16's recipes or a single-format
    /// NVFP4.
    #[test]
    fn cuda_experts_block_32_s_kernels_are_wanted_for_a_csf0_v1_module_alone() {
        assert_eq!(
            wants_block32(
                r#"{"quantization_config": {"quant_method": "modelopt", "quant_algo": "MIXED_PRECISION", "quantized_layers":
 {"m.3.experts": {"quant_algo": "NVFP4", "group_size": 32, "weight_scale_encoding": "csf0_v1"},
  "m.45.experts": {"quant_algo": "W4A16_NVFP4", "group_size": 16}}}}"#
            ),
            Ok(Some(Values::E2m1))
        );
        assert_eq!(
            wants_block32(
                r#"{"quantization_config": {"quant_method": "modelopt", "quant_algo": "MIXED_PRECISION", "quantized_layers":
 {"m.3.experts": {"quant_algo": "NVFP4", "group_size": 16}, "m.45.experts": {"quant_algo": "W4A16_NVFP4", "group_size": 16}}}}"#
            ),
            Ok(None)
        );
        assert_eq!(
            wants_block32(
                r#"{"quantization_config": {"quant_method": "modelopt", "quant_algo": "NVFP4", "config_groups":
 {"g": {"weights": {"num_bits": 4, "type": "float", "group_size": 16}}}}}"#
            ),
            Ok(None)
        );
    }

    /// Mirrors `cuda_experts.zig:117`: NVFP4_NZ5's modules want block 32's
    /// nz5 kernels, and a checkpoint mixing them with E2M1's `csf0_v1` is
    /// refused by the entry admission too.
    #[test]
    fn cuda_experts_nvfp4_nz5_wants_block_32_nz5_and_mixing_with_e2m1_is_refused() {
        assert_eq!(
            wants_block32(
                r#"{"quantization_config": {"quant_method": "modelopt", "quant_algo": "MIXED_PRECISION", "quantized_layers":
 {"m.3.experts": {"quant_algo": "NVFP4_NZ5", "group_size": 32, "weight_scale_encoding": "csf0_v1", "code_map": "e2m1_nz5"},
  "m.45.experts": {"quant_algo": "W4A16_NVFP4", "group_size": 16}}}}"#
            ),
            Ok(Some(Values::Nz5))
        );
        let mixed = r#"{"quantization_config": {"quant_method": "modelopt", "quant_algo": "MIXED_PRECISION", "quantized_layers":
 {"m.3.experts": {"quant_algo": "NVFP4_NZ5", "group_size": 32, "weight_scale_encoding": "csf0_v1"},
  "m.4.experts": {"quant_algo": "NVFP4", "group_size": 32, "weight_scale_encoding": "csf0_v1"}}}}"#;
        assert_eq!(wants_block32(mixed), Err(Error::UnsupportedQuant));
        let mut why = Why::default();
        assert_eq!(
            cuda_formats::admit(mixed, &mut why),
            Err(cuda_formats::ReadError::BadNvfp4)
        );
        assert!(why.text().contains("both NVFP4 and NVFP4_NZ5"));
    }

    /// Mirrors `cuda_experts.zig:135`: plan sizes as the Python family's,
    /// plus the wide-tile reader's defaults/refusal.
    #[test]
    fn cuda_experts_plan_sizes_as_the_python_family_s() {
        assert_eq!(1, max_items(1, 257, TILE)); // upstream: 1 + 0
        assert_eq!(9 + 2, max_items(45, 9, TILE));
        assert_eq!(STAGED_TILE, prompt_tile());
        assert_eq!(64, prompt_tile());
        assert_eq!(128, PAIR_TILE);
        assert!(!wide_expert_tile_with(None).unwrap());
        assert!(!wide_expert_tile_with(Some("0")).unwrap());
        assert!(wide_expert_tile_with(Some("1")).unwrap());
        assert!(wide_expert_tile_with(Some("2")).is_err());
    }
}
