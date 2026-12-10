//! EXL3 metadata dialect admission; tensor shapes, scale storage and marker
//! bytes remain loader responsibilities.
//!
//! Port of `families/deepseek_v41/checkpoint_metadata.zig` (30 lines).

use serde_json::Value;

/// Why the metadata is refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadConfig,
    MissingField,
    UnsupportedCheckpoint,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::BadConfig => "BadConfig",
            Error::MissingField => "MissingField",
            Error::UnsupportedCheckpoint => "UnsupportedCheckpoint",
        })
    }
}

impl std::error::Error for Error {}

/// Admits a quantization metadata block: an EXL3 dialect, legacy 1.x as is,
/// or dsq-1 with its codebook and output scale policy
/// (checkpoint_metadata.zig:5 require).
///
/// # Errors
/// A non-object block, a missing named field, or an unsupported dialect.
pub fn require(quant: &Value) -> Result<(), Error> {
    let Some(object) = quant.as_object() else {
        return Err(Error::BadConfig);
    };
    let method = object.get("quant_method").ok_or(Error::MissingField)?;
    let version = object.get("version").ok_or(Error::MissingField)?;
    let (Some(method), Some(version)) = (method.as_str(), version.as_str()) else {
        return Err(Error::UnsupportedCheckpoint);
    };
    if method != "exl3" {
        return Err(Error::UnsupportedCheckpoint);
    }
    // legacy 1.x metadata keeps its existing admission
    if version == "1" || version.starts_with("1.") {
        return Ok(());
    }
    if !dsq1(version) {
        return Err(Error::UnsupportedCheckpoint);
    }
    let codebook = object.get("codebook").ok_or(Error::MissingField)?;
    let scales = object.get("out_scales").ok_or(Error::MissingField)?;
    let (Some(codebook), Some(scales)) = (codebook.as_str(), scales.as_str()) else {
        return Err(Error::UnsupportedCheckpoint);
    };
    let supported = codebook == "inst3" || codebook == "mcg" || codebook == "mul1";
    if !supported || scales != "always" {
        return Err(Error::UnsupportedCheckpoint);
    }
    Ok(())
}

/// A format identifier, optionally followed by a parenthesized producer
/// annotation; never a producer allowlist (checkpoint_metadata.zig:22).
fn dsq1(version: &str) -> bool {
    if version == "dsq-1" {
        return true;
    }
    let prefix = "dsq-1 (";
    if !version.starts_with(prefix) || !version.ends_with(')') {
        return false;
    }
    let annotation = &version[prefix.len()..version.len() - 1];
    if annotation.trim_matches(' ').is_empty() {
        return false;
    }
    annotation
        .bytes()
        .all(|ch| (32..=126).contains(&ch) && ch != b'(' && ch != b')')
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// Legacy 1.x is admitted, dsq-1 with its policy, and every other dialect
    /// refused by name (checkpoint_metadata.zig:5).
    #[test]
    fn the_metadata_dialects_are_admitted_by_name() {
        assert_eq!(
            require(&json!({"quant_method": "exl3", "version": "1"})),
            Ok(())
        );
        assert_eq!(
            require(&json!({"quant_method": "exl3", "version": "1.2"})),
            Ok(())
        );
        assert_eq!(require(&json!([1])).err(), Some(Error::BadConfig));
        assert_eq!(require(&json!({})).err(), Some(Error::MissingField));
        assert_eq!(
            require(&json!({"quant_method": "gptq", "version": "1"})).err(),
            Some(Error::UnsupportedCheckpoint)
        );
        assert_eq!(
            require(&json!({"quant_method": "exl3", "version": 1})).err(),
            Some(Error::UnsupportedCheckpoint)
        );
        // dsq-1 needs its codebook and output scale policy
        let dsq = json!({"quant_method": "exl3", "version": "dsq-1", "codebook": "mcg", "out_scales": "always"});
        assert_eq!(require(&dsq), Ok(()));
        assert_eq!(
            require(
                &json!({"quant_method": "exl3", "version": "dsq-1 (my producer)", "codebook": "inst3", "out_scales": "always"})
            ),
            Ok(())
        );
        assert_eq!(
            require(&json!({"quant_method": "exl3", "version": "dsq-1", "out_scales": "always"}))
                .err(),
            Some(Error::MissingField)
        );
        assert_eq!(
            require(&json!({"quant_method": "exl3", "version": "dsq-1", "codebook": "bad", "out_scales": "always"})).err(),
            Some(Error::UnsupportedCheckpoint)
        );
        assert_eq!(
            require(&json!({"quant_method": "exl3", "version": "dsq-1", "codebook": "mcg", "out_scales": "never"})).err(),
            Some(Error::UnsupportedCheckpoint)
        );
        // an empty or punctuated annotation is no dialect
        for bad in ["dsq-1 ()", "dsq-1 ( )", "dsq-1 (a(b)", "dsq-2"] {
            assert_eq!(
                require(&json!({"quant_method": "exl3", "version": bad, "codebook": "mcg", "out_scales": "always"})).err(),
                Some(Error::UnsupportedCheckpoint),
                "{bad}"
            );
        }
    }
}
