//! Fail-closed F32 BiasCorr sidecar loader, tracker, and verifier for XPU W4K
//! models.
//!
//! Port of `zig/src/xpu/biascorr.zig` (193 lines), including both upstream
//! tests. The device checkpoint/mmap sidecar open is hardware/loader glue and
//! is left unported; the canonical names, coverage arithmetic and vector
//! validation are ported.

pub use crate::dev::Tensor;

/// The environment variable naming the sidecar file.
pub const ENV_NAME: &str = "XPU_BIASCORR_FILE";

/// The projection weight suffixes a BiasCorr vector can follow.
///
/// Upstream: `biascorr.zig:7  const weight_suffixes`.
pub const WEIGHT_SUFFIXES: [&str; 12] = [
    ".mlp.gate_proj.weight",
    ".mlp.up_proj.weight",
    ".mlp.down_proj.weight",
    ".self_attn.q_proj.weight",
    ".self_attn.k_proj.weight",
    ".self_attn.v_proj.weight",
    ".self_attn.o_proj.weight",
    ".linear_attn.in_proj_qkv.weight",
    ".linear_attn.in_proj_z.weight",
    ".linear_attn.in_proj_a.weight",
    ".linear_attn.in_proj_b.weight",
    ".linear_attn.out_proj.weight",
];

/// Upstream: `biascorr.zig:22  pub fn envEnabled`.
pub fn env_enabled() -> bool {
    std::env::var(ENV_NAME)
        .map(|v| !v.is_empty())
        .unwrap_or(false)
}

/// Upstream: `biascorr.zig:27  pub fn supportsFamily`.
pub fn supports_family(model_type: &str) -> bool {
    model_type == "qwen3_5"
}

fn canonical(name: &str) -> &str {
    if let Some(rest) = name.strip_prefix("language_model.") {
        return rest;
    }
    if let Some(rest) = name.strip_prefix("model.language_model.") {
        return rest;
    }
    name
}

/// Upstream: `biascorr.zig:37  fn projectionWeight`.
pub fn projection_weight(name: &str) -> bool {
    let c = canonical(name);
    if !c.contains(".layers.") {
        return false;
    }
    WEIGHT_SUFFIXES.iter().any(|suffix| c.ends_with(suffix))
}

fn expected_count(tensors: &[Tensor<'_>], before: usize) -> usize {
    tensors[..before]
        .iter()
        .filter(|t| projection_weight(t.name))
        .count()
}

fn matching_weight_n(tensors: &[Tensor<'_>], before: usize, bias_base: &str) -> Option<usize> {
    for t in &tensors[..before] {
        if !projection_weight(t.name) {
            continue;
        }
        let cn = canonical(t.name);
        let Some(base) = cn.strip_suffix(".weight") else {
            continue;
        };
        if base == bias_base {
            return Some(t.shape[0] as usize);
        }
    }
    None
}

/// A refused BiasCorr vector/sidecar.
///
/// Upstream: `biascorr.zig`'s named error set.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadBiasCorrVector,
    NonFiniteBiasCorr,
    BadBiasCorrSidecar,
    UnusedBiasCorrTensor,
    IncompleteBiasCorrCoverage,
    EmptyBiasCorrSidecar,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for Error {}

/// Validates one F32 vector of `full_n` finite values.
///
/// Upstream: `biascorr.zig:62  fn validateVector`.
pub fn validate_vector(t: &Tensor<'_>, full_n: usize) -> Result<(), Error> {
    if t.dtype != "F32"
        || t.rank != 1
        || t.shape[0] as usize != full_n
        || t.bytes.len() != full_n * 4
    {
        return Err(Error::BadBiasCorrVector);
    }
    for i in 0..full_n {
        let v = f32::from_le_bytes([
            t.bytes[4 * i],
            t.bytes[4 * i + 1],
            t.bytes[4 * i + 2],
            t.bytes[4 * i + 3],
        ]);
        if !v.is_finite() {
            return Err(Error::NonFiniteBiasCorr);
        }
    }
    Ok(())
}

fn allow_partial() -> bool {
    std::env::var("XPU_BIASCORR_ALLOW_PARTIAL")
        .map(|v| v == "1")
        .unwrap_or(false)
}

/// Validates sidecar tensors (`tensors[start..]`) against the base
/// checkpoint's decoder projections (`tensors[..start]`).
///
/// Upstream: `biascorr.zig:75  fn validateCoverage`.
pub fn validate_coverage(tensors: &[Tensor<'_>], start: usize) -> Result<(), Error> {
    let expected = expected_count(tensors, start);
    let mut recognized: usize = 0;
    for t in &tensors[start..] {
        let cn = canonical(t.name);
        let Some(base) = cn.strip_suffix(".bias_corr") else {
            return Err(Error::BadBiasCorrSidecar);
        };
        let Some(full_n) = matching_weight_n(tensors, start, base) else {
            return Err(Error::UnusedBiasCorrTensor);
        };
        validate_vector(t, full_n)?;
        recognized += 1;
    }
    if recognized < expected && !allow_partial() {
        return Err(Error::IncompleteBiasCorrCoverage);
    }
    Ok(())
}

/// Upstream: `biascorr.zig:98  pub const BiasSidecar`.
pub struct BiasSidecar {
    pub start: usize,
    pub count: usize,
    pub sha: [u8; 32],
    pub path_disp: String,
    pub used: Vec<bool>,
}

impl BiasSidecar {
    /// Upstream: `biascorr.zig:121  pub fn tracker`.
    pub fn tracker_range(&self) -> Option<(usize, &[bool])> {
        if self.count > 0 {
            Some((self.start, &self.used))
        } else {
            None
        }
    }

    /// Verifies every sidecar tensor was matched and checks partial coverage.
    ///
    /// Upstream: `biascorr.zig:125  pub fn finishAndLog`.
    pub fn finish(&self, tensors: &[Tensor<'_>]) -> Result<usize, Error> {
        if self.count == 0 {
            return Ok(0);
        }
        let mut matched: usize = 0;
        for (i, &u) in self.used.iter().enumerate() {
            if !u {
                let _ = tensors[self.start + i].name;
                return Err(Error::UnusedBiasCorrTensor);
            }
            matched += 1;
        }
        let expected = expected_count(tensors, self.start);
        if matched < expected && !allow_partial() {
            return Err(Error::IncompleteBiasCorrCoverage);
        }
        Ok(matched)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors biascorr.zig:159: biascorr projection names are canonical across
    /// checkpoint prefixes.
    #[test]
    fn biascorr_projection_names_are_canonical_across_checkpoint_prefixes() {
        assert!(projection_weight(
            "language_model.model.layers.0.mlp.gate_proj.weight"
        ));
        assert!(projection_weight(
            "model.language_model.model.layers.0.self_attn.o_proj.weight"
        ));
        assert!(projection_weight(
            "model.layers.0.linear_attn.in_proj_qkv.weight"
        ));
        assert!(!projection_weight("language_model.lm_head.weight"));
        assert!(!projection_weight(
            "model.layers.0.linear_attn.conv1d.weight"
        ));
        assert!(supports_family("qwen3_5"));
        assert!(!supports_family("gemma4"));
    }

    /// Mirrors biascorr.zig:169: biascorr expected count covers the 496
    /// decoder projections.
    #[test]
    fn biascorr_expected_count_covers_the_496_decoder_projections() {
        let suffixes = [
            "linear_attn.in_proj_qkv.weight",
            "linear_attn.in_proj_z.weight",
            "linear_attn.in_proj_a.weight",
            "linear_attn.in_proj_b.weight",
            "linear_attn.out_proj.weight",
            "mlp.gate_proj.weight",
            "mlp.up_proj.weight",
            "mlp.down_proj.weight",
        ];
        let attn_suffixes = [
            "self_attn.q_proj.weight",
            "self_attn.k_proj.weight",
            "self_attn.v_proj.weight",
            "self_attn.o_proj.weight",
            "mlp.gate_proj.weight",
            "mlp.up_proj.weight",
            "mlp.down_proj.weight",
        ];
        let mut names = Vec::new();
        for layer in 0..64 {
            let attn = (layer + 1) % 4 == 0;
            let list: &[&str] = if attn {
                &attn_suffixes
            } else {
                &suffixes
            };
            for suffix in list {
                names.push(format!("language_model.model.layers.{layer}.{suffix}"));
            }
        }
        let tensors: Vec<Tensor<'_>> = names
            .iter()
            .map(|name| Tensor {
                name,
                dtype: "I32",
                shape: [1, 0, 0, 0, 0, 0, 0, 0],
                rank: 2,
                bytes: &[],
            })
            .collect();
        assert_eq!(expected_count(&tensors, tensors.len()), 496);
    }

    /// Port-added: vector validation refuses wrong metadata, ragged bytes and
    /// non-finite values, and accepts a finite F32 vector.
    #[test]
    fn vector_validation_refuses_bad_metadata_ragged_bytes_and_non_finite_values() {
        let good = [1.0f32, -2.5];
        let bytes: Vec<u8> = good.iter().flat_map(|v| v.to_le_bytes()).collect();
        let t = Tensor {
            name: "model.layers.0.mlp.gate_proj.bias_corr",
            dtype: "F32",
            shape: [2, 0, 0, 0, 0, 0, 0, 0],
            rank: 1,
            bytes: &bytes,
        };
        assert_eq!(validate_vector(&t, 2), Ok(()));
        assert_eq!(validate_vector(&t, 3), Err(Error::BadBiasCorrVector));
        let nan = [f32::NAN];
        let nbytes: Vec<u8> = nan.iter().flat_map(|v| v.to_le_bytes()).collect();
        let nt = Tensor {
            shape: [1, 0, 0, 0, 0, 0, 0, 0],
            bytes: &nbytes,
            ..t
        };
        assert_eq!(validate_vector(&nt, 1), Err(Error::NonFiniteBiasCorr));
    }
}
