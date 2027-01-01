//! Captured aot.json parsing without loading any cubin.
//!
//! Host port of the `parseSpecs` half of `zig/src/cuda/aot.zig:54` and its
//! per-spec PDL validation via `zig/src/cuda/aot_pdl.zig:7`. `aot::Set::load`
//! still reads its own JSON directly; this host seam is production-ready but
//! not yet wired into the CUDA loader (documented gap).

use crate::aot::{ConstJson, KernelJson};
use crate::aot_pdl::{Const, PdlMismatch, validate};
use serde::Deserialize;
use std::collections::HashMap;

/// The parsed aot.json shape (upstream `SetJson`, `aot.zig:47`).
#[derive(Deserialize)]
pub struct SpecSet {
    #[serde(default)]
    pub kernels: Vec<KernelJson>,
}

/// Parse failures: serde's JSON error or the first PDL inconsistency.
///
/// Upstream `parseSpecs` (`aot.zig:54`) returns either a JSON parse error or
/// `error.PdlMismatch` from `aot_pdl.validate`.
#[derive(Debug)]
pub enum Error {
    Json(serde_json::Error),
    Pdl(PdlMismatch),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Json(e) => write!(f, "{e}"),
            Error::Pdl(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for Error {}

impl From<serde_json::Error> for Error {
    fn from(e: serde_json::Error) -> Error {
        Error::Json(e)
    }
}

fn pdl_consts(consts: &HashMap<String, ConstJson>) -> HashMap<String, Const> {
    consts
        .iter()
        .map(|(name, c)| {
            (
                name.clone(),
                Const {
                    int: c.int,
                    f32: c.f32,
                },
            )
        })
        .collect()
}

/// Parses `aot.json` and validates every kernel's PDL flag against its
/// compiled `PDL` constexpr before any cubin could be opened.
///
/// Upstream: `aot.zig:54  pub fn parseSpecs`.
///
/// # Errors
/// [`Error::Json`] on malformed JSON, [`Error::Pdl`] for the first kernel
/// whose `pdl` flag disagrees with its `PDL` constexpr.
pub fn parse_specs(text: &str) -> Result<SpecSet, Error> {
    let parsed: SpecSet = serde_json::from_str(text)?;
    for k in &parsed.kernels {
        let consts = pdl_consts(&k.consts);
        validate(&k.name, k.pdl, &consts).map_err(Error::Pdl)?;
    }
    Ok(parsed)
}

#[cfg(test)]
mod tests {
    use super::*;

    const DISABLED: &str = concat!(
        r#"{"kernels":[{"fn":"test","hash":"ab","name":"disabled_pdl","num_warps":4,"#,
        r#" "pdl":true,"params":[],"consts":{"PDL":{"int":0}}}]}"#
    );
    const ENABLED: &str = concat!(
        r#"{"kernels":[{"fn":"test","hash":"ab","name":"enabled_pdl","num_warps":4,"#,
        r#" "pdl":false,"params":[],"consts":{"PDL":{"int":1}}}]}"#
    );

    fn refused(text: &str) {
        match parse_specs(text) {
            Ok(_) => panic!("ExpectedPdlRefusal"),
            Err(Error::Pdl(PdlMismatch)) => {}
            Err(other) => panic!("expected PdlMismatch, got {other}"),
        }
    }

    /// Mirrors `aot_pdl_test.zig:20`: disabled constexpr refuses an enabled
    /// launch.
    #[test]
    fn captured_pdl_disabled_constexpr_refuses_an_enabled_launch() {
        refused(DISABLED);
    }

    /// Mirrors `aot_pdl_test.zig:24`: enabled constexpr refuses a disabled
    /// launch.
    #[test]
    fn captured_pdl_enabled_constexpr_refuses_a_disabled_launch() {
        refused(ENABLED);
    }

    /// Mirrors `aot_pdl_test.zig:28`: every spec is checked before any cubin
    /// is opened.
    ///
    /// Labelled adaptation: upstream writes `aot.json` into a temp directory
    /// and calls `aot.Set.load` with an undefined driver to prove the PDL
    /// refusal happens before the driver is touched. Here `parse_specs` is
    /// the parser-only seam and never opens a file or driver; integration
    /// into `aot::Set::load` is a documented gap.
    #[test]
    fn captured_pdl_every_spec_is_checked_before_any_cubin_is_opened() {
        const FIRST: &str = concat!(
            r#"{"kernels":[{"fn":"test","hash":"cd","name":"valid_first","num_warps":4,"#,
            r#""params":[],"consts":{}},"#
        );
        for text in [DISABLED, ENABLED] {
            let both = format!("{FIRST}{}", &text[12..]);
            refused(&both);
        }
    }

    /// Mirrors `aot_pdl_test.zig:46`: missing or non-boolean constexpr cannot
    /// enable overlap.
    #[test]
    fn captured_pdl_missing_or_non_boolean_constexpr_cannot_enable_overlap() {
        let bad = [
            "{}",
            r#"{"PDL":{}}"#,
            r#"{"PDL":{"f32":1}}"#,
            r#"{"PDL":{"int":2}}"#,
            r#"{"PDL":{"int":-1}}"#,
            r#"{"PDL":{"int":1,"f32":0}}"#,
        ];
        for consts in bad {
            let text = String::from(
                r#"{"kernels":[{"fn":"test","hash":"ab","name":"invalid_pdl","num_warps":4,"pdl":true,"params":[],"consts":"#,
            ) + consts
                + "}]}";
            refused(&text);
        }
    }

    /// Mirrors `aot_pdl_test.zig:61`: matching flags and legacy non-PDL specs
    /// keep their metadata.
    #[test]
    fn captured_pdl_matching_flags_and_legacy_non_pdl_specs_keep_their_metadata() {
        const GOOD: &str = r#"{"kernels":[
            {"fn":"test","hash":"ab","name":"off","num_warps":4,"pdl":false,"params":[],"consts":{"PDL":{"int":0}}},
            {"fn":"test","hash":"cd","name":"on","num_warps":4,"pdl":true,"params":[],"consts":{"PDL":{"int":1}}},
            {"fn":"test","hash":"ef","name":"legacy","num_warps":4,"params":[],"consts":{}},
            {"fn":"test","hash":"aa","name":"default_off","num_warps":4,"params":[],"consts":{"PDL":{"int":0}}}
        ]}"#;
        let parsed = parse_specs(GOOD).expect("matching PDL metadata");
        assert_eq!(parsed.kernels.len(), 4);
        let want = [false, true, false, false];
        for (k, want) in parsed.kernels.iter().zip(want) {
            assert_eq!(k.pdl, want, "{}", k.name);
        }
    }

    /// Port-added: malformed JSON is reported as `Error::Json`, not a PDL
    /// refusal.
    #[test]
    fn port_added_malformed_json_is_reported_as_json_error() {
        assert!(matches!(parse_specs("{"), Err(Error::Json(_))));
    }
}
