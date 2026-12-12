//! Strict scalar-rank PEFT LoRA configuration, including target-module
//! admission.
//!
//! Port of `zig/src/core/runtime_lora_config.zig` (84 lines).

use serde_json::{Map, Value};

/// One adapter's settings.
///
/// Upstream: `runtime_lora_config.zig:4  pub const Config`.
#[derive(Clone, Debug, PartialEq)]
pub struct Config {
    pub rank: usize,
    pub alpha: f64,
    pub scale: f64,
    pub target_modules: Option<Vec<String>>,
}

/// The adapter config's refusals (upstream's error set plus the JSON).
#[derive(Debug)]
pub enum Error {
    InvalidRank,
    InvalidAlpha,
    InvalidTargetModules,
    UnsupportedTargetModules,
    UnsupportedAdapterType,
    UnsupportedLoRAVariant,
    InvalidAdapterConfig,
    Json(serde_json::Error),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::InvalidRank => "InvalidRank",
            Error::InvalidAlpha => "InvalidAlpha",
            Error::InvalidTargetModules => "InvalidTargetModules",
            Error::UnsupportedTargetModules => "UnsupportedTargetModules",
            Error::UnsupportedAdapterType => "UnsupportedAdapterType",
            Error::UnsupportedLoRAVariant => "UnsupportedLoRAVariant",
            Error::InvalidAdapterConfig => "InvalidAdapterConfig",
            Error::Json(e) => return e.fmt(f),
        })
    }
}

impl std::error::Error for Error {}

impl From<serde_json::Error> for Error {
    fn from(e: serde_json::Error) -> Self {
        Error::Json(e)
    }
}

impl Config {
    /// The rank's upper bound: 2 to the width of `usize`.
    fn rank_end() -> f64 {
        2f64.powi(usize::BITS as i32)
    }

    /// Checks the rank, alpha/scale and target-module list.
    ///
    /// Upstream: `runtime_lora_config.zig:10  pub fn validate`.
    ///
    /// # Errors
    /// [`Error::InvalidRank`], [`Error::InvalidAlpha`],
    /// [`Error::InvalidTargetModules`] or [`Error::UnsupportedTargetModules`].
    pub fn validate(&self) -> Result<(), Error> {
        let end = Self::rank_end();
        let rf = self.rank as f64;
        if self.rank == 0 || rf < 1.0 || rf >= end {
            return Err(Error::InvalidRank);
        }
        if !self.alpha.is_finite() || self.alpha < 0.0 {
            return Err(Error::InvalidAlpha);
        }
        if self.scale != self.alpha / rf || !self.scale.is_finite() {
            return Err(Error::InvalidAlpha);
        }
        if let Some(declared) = &self.target_modules {
            if declared.is_empty() {
                return Err(Error::InvalidTargetModules);
            }
            for (i, target) in declared.iter().enumerate() {
                if target.is_empty() || target == "all-linear" {
                    return Err(Error::UnsupportedTargetModules);
                }
                if declared[..i].contains(target) {
                    return Err(Error::InvalidTargetModules);
                }
            }
        }
        Ok(())
    }

    /// Whether a module name is targeted: its exact name, or a dot before the
    /// pattern's suffix.
    ///
    /// Upstream: `runtime_lora_config.zig:25  pub fn targets`.
    pub fn targets(&self, module: &str) -> bool {
        let Some(patterns) = &self.target_modules else {
            return true;
        };
        for pattern in patterns {
            if module == pattern {
                return true;
            }
            if module.len() > pattern.len() + 1
                && module.ends_with(pattern.as_str())
                && module.as_bytes()[module.len() - pattern.len() - 1] == b'.'
            {
                return true;
            }
        }
        false
    }
}

fn number(v: Option<&Value>) -> Option<f64> {
    match v? {
        Value::Number(n) => n.as_f64(),
        _ => None,
    }
}

fn enabled(o: &Map<String, Value>, key: &str) -> bool {
    matches!(o.get(key), Some(Value::Bool(true)))
}

fn non_empty(o: &Map<String, Value>, key: &str) -> bool {
    match o.get(key) {
        None => false,
        Some(Value::Object(m)) => !m.is_empty(),
        Some(Value::Array(a)) => !a.is_empty(),
        Some(Value::Null) => false,
        Some(_) => true,
    }
}

/// One adapter_config.json.
///
/// Upstream: `runtime_lora_config.zig:58  pub fn parse`.
///
/// # Errors
/// The JSON's own error, [`Error::InvalidAdapterConfig`] for a non-object, and
/// the validation's refusals or an unsupported PEFT variant.
pub fn parse(json: &[u8]) -> Result<Config, Error> {
    let root: Value = serde_json::from_slice(json)?;
    let Value::Object(o) = &root else {
        return Err(Error::InvalidAdapterConfig);
    };
    if let Some(kind) = o.get("peft_type") {
        if !matches!(kind, Value::String(s) if s == "LORA") {
            return Err(Error::UnsupportedAdapterType);
        }
    }
    for key in ["use_dora", "use_rslora", "fan_in_fan_out"] {
        if enabled(o, key) {
            return Err(Error::UnsupportedLoRAVariant);
        }
    }
    for key in ["rank_pattern", "alpha_pattern", "modules_to_save"] {
        if non_empty(o, key) {
            return Err(Error::UnsupportedLoRAVariant);
        }
    }
    if let Some(bias) = o.get("bias") {
        if !matches!(bias, Value::String(s) if s == "none") {
            return Err(Error::UnsupportedLoRAVariant);
        }
    }
    let rank_value = number(o.get("r")).ok_or(Error::InvalidRank)?;
    let alpha = number(o.get("lora_alpha")).ok_or(Error::InvalidAlpha)?;
    let end = Config::rank_end();
    if !rank_value.is_finite()
        || rank_value < 1.0
        || rank_value != rank_value.floor()
        || rank_value >= end
    {
        return Err(Error::InvalidRank);
    }
    let rank = rank_value as usize;
    let mut targets: Option<Vec<String>> = None;
    if let Some(value) = o.get("target_modules") {
        let Value::Array(items) = value else {
            return Err(Error::InvalidTargetModules);
        };
        let mut owned = Vec::with_capacity(items.len());
        for entry in items {
            let Value::String(s) = entry else {
                return Err(Error::InvalidTargetModules);
            };
            owned.push(s.clone());
        }
        targets = Some(owned);
    }
    let result = Config {
        rank,
        alpha,
        scale: alpha / rank_value,
        target_modules: targets,
    };
    result.validate()?;
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream has no walk for the parser; this one pins the admitted adapter,
    /// the target matching and the derivation.
    #[test]
    fn the_adapter_is_admitted_and_matches_targets() {
        let c = parse(
            br#"{"peft_type": "LORA", "r": 8, "lora_alpha": 16, "target_modules": ["q_proj", "k_proj"]}"#,
        )
        .expect("the released adapter");
        assert_eq!(c.rank, 8);
        assert_eq!(c.alpha, 16.0);
        assert_eq!(c.scale, 2.0);
        assert!(c.targets("q_proj"));
        assert!(c.targets("model.layers.0.self_attn.q_proj"));
        assert!(c.targets("k_proj"));
        assert!(!c.targets("o_proj"));
        assert!(!c.targets("xq_proj"));
        assert!(!c.targets("q_proj_x"));
        let bare = parse(br#"{"r": 4, "lora_alpha": 4}"#).expect("no targets");
        assert!(bare.targets("anything"));
        assert_eq!(
            parse(br#"{"peft_type": "OTHER", "r": 4, "lora_alpha": 4}"#)
                .err()
                .map(|e| e.to_string()),
            Some("UnsupportedAdapterType".to_string())
        );
    }

    /// Upstream has no walk for the refusals; this one pins each.
    #[test]
    fn the_unsupported_adapters_are_refused() {
        for doc in [
            br#"{"r": 0, "lora_alpha": 4}"#.as_slice(),
            br#"{"r": 1.5, "lora_alpha": 4}"#,
            br#"{"r": 4, "lora_alpha": -1}"#,
            br#"{"r": 4}"#,
            br#"{"r": 4, "lora_alpha": 4, "target_modules": []}"#,
            br#"{"r": 4, "lora_alpha": 4, "target_modules": ["all-linear"]}"#,
            br#"{"r": 4, "lora_alpha": 4, "target_modules": ["q", "q"]}"#,
            br#"{"r": 4, "lora_alpha": 4, "use_dora": true}"#,
            br#"{"r": 4, "lora_alpha": 4, "rank_pattern": {"q": 2}}"#,
            br#"{"r": 4, "lora_alpha": 4, "bias": "lora"}"#,
            br#"not json"#,
            br#"[]"#,
        ] {
            assert!(parse(doc).is_err(), "{}", String::from_utf8_lossy(doc));
        }
        // a scale that is not alpha / rank is refused by validate
        let bad = Config {
            rank: 4,
            alpha: 4.0,
            scale: 2.0,
            target_modules: None,
        };
        assert!(matches!(bad.validate(), Err(Error::InvalidAlpha)));
    }
}
