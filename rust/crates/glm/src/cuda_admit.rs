//! GLM's CUDA admission from config.json: TFQ by its files, EXL3 by its block, the rest ModelOpt.
//!
//! Port of `zig/src/families/glm/cuda_admit.zig` (52 lines): `admit` (:8),
//! `spark_mul1` (:16) and both inline walks (:21, :44). The EXL3 and
//! ModelOpt/TFQ format admissions are the ported `cuda_exl3` and
//! `cuda_formats` modules.

use tensorfold_core::modelopt::{self, Why};

use crate::cuda_exl3;
use crate::cuda_formats::{self, ReadError};

/// Why the admission dispatch refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AdmitError {
    UnsupportedQuant,
    Modelopt(modelopt::Error),
    Formats(ReadError),
}

impl std::fmt::Display for AdmitError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            AdmitError::UnsupportedQuant => f.write_str("UnsupportedQuant"),
            AdmitError::Modelopt(e) => e.fmt(f),
            AdmitError::Formats(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for AdmitError {}

impl From<modelopt::Error> for AdmitError {
    fn from(e: modelopt::Error) -> AdmitError {
        match e {
            modelopt::Error::UnsupportedQuant => AdmitError::UnsupportedQuant,
            e => AdmitError::Modelopt(e),
        }
    }
}

impl From<ReadError> for AdmitError {
    fn from(e: ReadError) -> AdmitError {
        match e {
            ReadError::Modelopt(modelopt::Error::UnsupportedQuant) => AdmitError::UnsupportedQuant,
            e => AdmitError::Formats(e),
        }
    }
}

/// Whether the engine reads this checkpoint; `is_tfq` from cuda_tfq3.isTfq3 (its tables, not config.json).
///
/// Upstream: `cuda_admit.zig:8  pub fn admit`.
///
/// # Errors
/// EXL3's or the stored-format admission's refusal.
pub fn admit(config_json: &str, is_tfq: bool, why: &mut Why) -> Result<(), AdmitError> {
    if is_tfq {
        return Ok(());
    }
    if cuda_exl3::is_exl3(config_json) {
        cuda_exl3::admit(config_json, why).map_err(AdmitError::from)
    } else {
        cuda_formats::admit(config_json, why).map_err(AdmitError::from)
    }
}

/// The quantization block of 0xSero/GLM-5.3-Flash-EXL3-Spark at 2642851741 (its other fields left out).
///
/// Upstream: `cuda_admit.zig:16  pub const spark_mul1`.
pub const SPARK_MUL1: &str = concat!(
    "{\"model_type\": \"glm5_next\", \"quantization_config\": {\"quant_method\": \"exl3\", \"version\": \"1.4.4\", \"bits\": 2.05,\n",
    " \"head_bits\": 5, \"out_scales\": \"always\", \"codebook\": \"mul1\"}}"
);

#[cfg(test)]
mod tests {
    use super::*;

    /// The published Spark fixture copied byte-identically from
    /// `zig/src/families/glm/spark_mul1_fixture.json`.
    const SPARK_FIXTURE: &str = include_str!("../fixtures/spark_mul1_fixture.json");

    /// Upstream: `cuda_admit.zig:21`'s walk.
    #[test]
    fn glm_exl3_the_cuda_checkpoints_served_on_2866350d5c_are_still_admitted() {
        let mut why = Why::default();
        let kept = [
            // the Mia-AiLab pack: mcg routed experts, the rest bf16
            r#"{"quantization_config": {"quant_method": "exl3", "bits": 4, "codebook": "mcg", "head_bits": 16}}"#,
            // the 3.5 bpw routed-experts-only pack: an average, no "bits"
            r#"{"quantization_config": {"quant_method": "exl3", "avg_bits": 3.5039, "codebook": "mcg", "head_bits": 16, "scope": "glm53_routed_experts_only"}}"#,
            // GLM-5.3-Flash NVFP4 (ModelOpt), one GB10 and two
            r#"{"quantization_config": {"quant_method": "modelopt", "quant_algo": "NVFP4", "config_groups":
 {"g": {"weights": {"num_bits": 4, "type": "float", "group_size": 16}}}}}"#,
            // ModelOpt MIXED_PRECISION
            r#"{"quantization_config": {"quant_method": "modelopt", "quant_algo": "MIXED_PRECISION", "quantized_layers": {
 "model.language_model.layers.3.mlp.experts.0.gate_proj": {"quant_algo": "NVFP4", "group_size": 16}}}}"#,
        ];
        for text in kept {
            admit(text, false, &mut why).unwrap();
        }
        // TFQ-4.5bit: its tables decide, whatever config.json declares
        for text in kept.into_iter().chain([SPARK_MUL1, "{}"]) {
            admit(text, true, &mut why).unwrap();
        }
    }

    /// Upstream: `cuda_admit.zig:44`'s walk.
    #[test]
    fn glm_exl3_an_all_exl3_mul1_checkpoint_is_refused_by_name_before_any_weight_is_read() {
        let mut why = Why::default();
        assert_eq!(
            admit(SPARK_MUL1, false, &mut why),
            Err(AdmitError::UnsupportedQuant)
        );
        assert_eq!(why.text(), cuda_exl3::MUL1_REFUSAL);
        // a mul1 block under text_config is the same kind
        assert_eq!(
            admit(
                r#"{"text_config": {"quantization_config": {"quant_method": "exl3", "bits": 4, "codebook": "mul1"}}}"#,
                false,
                &mut why
            ),
            Err(AdmitError::UnsupportedQuant)
        );
        assert_eq!(why.text(), cuda_exl3::MUL1_REFUSAL);
    }

    /// Port-added: the copied Spark fixture's `config` carries the same
    /// EXL3 mul1 refusal at the dispatch wrapper.
    #[test]
    fn the_copied_spark_fixture_config_is_refused_as_mul1() {
        let fixture: serde_json::Value = serde_json::from_str(SPARK_FIXTURE).unwrap();
        assert_eq!(
            fixture
                .get("repository")
                .and_then(serde_json::Value::as_str),
            Some("0xSero/GLM-5.3-Flash-EXL3-Spark")
        );
        let config_json = serde_json::to_string(fixture.get("config").unwrap()).unwrap();
        let mut why = Why::default();
        assert_eq!(
            admit(&config_json, false, &mut why),
            Err(AdmitError::UnsupportedQuant)
        );
        assert_eq!(why.text(), cuda_exl3::MUL1_REFUSAL);
    }
}
