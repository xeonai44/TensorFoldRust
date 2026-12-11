//! PLE specializes maintained Flash Next bodies, with explicit F32
//! convolution weights and kept row tails.
//!
//! Port of `zig/src/families/qwen4/metal_ple.zig` (112 lines) -- the source
//! half: the two kernel texts and their geometry edits. The `Kernels` struct
//! (pipelines, checked views and the two encodes over a command session)
//! rides the Metal device tranche.

use crate::config::Config;
use crate::hc_layout::{Geometry, HcError};
use tensorfold_flashnext::geometry_source::{self, HybridGeometrySourceChanged};

/// The generated kernels' names (metal_ple.zig:7 names).
pub const NAMES: [&str; 2] = ["qwen4_ple_gate", "qwen4_ple_conv"];

const GATE: &str =
    include_str!("../../../kernels/metal/flashnext/q4_ple_gate_6b4b48a5b2338042.metal");
const CONV: &str =
    include_str!("../../../kernels/metal/flashnext/q4_ple_conv_f30f7bbf4be76b4e.metal");

/// Why the PLE source was not produced: the HC geometry's, a moved source
/// boundary's, or the PLE geometry's.
#[derive(Debug, PartialEq, Eq)]
pub enum PleError {
    Hc(HcError),
    Changed,
    Qwen4PleGeometry,
}

impl std::fmt::Display for PleError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            PleError::Hc(e) => e.fmt(f),
            PleError::Changed => f.write_str("HybridGeometrySourceChanged"),
            PleError::Qwen4PleGeometry => f.write_str("Qwen4PleGeometry"),
        }
    }
}

impl std::error::Error for PleError {}

impl From<HcError> for PleError {
    fn from(e: HcError) -> Self {
        PleError::Hc(e)
    }
}

impl From<HybridGeometrySourceChanged> for PleError {
    fn from(_: HybridGeometrySourceChanged) -> Self {
        PleError::Changed
    }
}

/// The two kernels' generated source for `c`
/// (metal_ple.zig:8 source).
///
/// # Errors
/// A geometry refusal or a moved source boundary.
pub fn source(c: &Config) -> Result<String, PleError> {
    from(c, GATE, CONV)
}

/// The source over caller-supplied kernel texts (metal_ple.zig:11 from).
///
/// # Errors
/// A geometry refusal or a moved source boundary.
pub fn from(c: &Config, original: &str, conv: &str) -> Result<String, PleError> {
    Geometry {
        hidden: c.hidden,
        streams: c.streams,
    }
    .validate()?;
    if c.ple_conv < 1 || c.ngram < 2 {
        return Err(PleError::Qwen4PleGeometry);
    }
    const OLD_GATE: &str = "custom_kernel_q4_ple_gate_6b4b48a5b2338042_bfloat16_t_bfloat16_t_float_float_float_floatc_bfloat16_t_bfloat16_t";
    const OLD_CONV: &str = "custom_kernel_q4_ple_conv_f30f7bbf4be76b4e_bfloat16_t_float_bfloat16_t_bfloat16_t_bfloat16_t";
    let mut gate = geometry_source::once(
        &geometry_source::reserved_function(original, OLD_GATE, "[[kernel]]", 256)?,
        OLD_GATE,
        NAMES[0],
    )?;
    let mut body = geometry_source::once(
        &geometry_source::reserved_function(conv, OLD_CONV, "[[kernel]]", 256)?,
        OLD_CONV,
        NAMES[1],
    )?;
    for (before, after) in [
        (
            "constexpr int S = 4;",
            format!("constexpr int S = {};", c.streams),
        ),
        (
            "constexpr int D = 2560;",
            format!("constexpr int D = {};", c.hidden),
        ),
    ] {
        gate = geometry_source::once(&gate, before, &after)?;
        body = geometry_source::once(&body, before, &after)?;
    }
    body = geometry_source::once(
        &body,
        "constexpr int TAPS = 4;",
        &format!("constexpr int TAPS = {};", c.ple_conv),
    )?;
    body = geometry_source::once(
        &body,
        "constexpr int DIL = 3;",
        &format!("constexpr int DIL = {};", c.ngram),
    )?;
    gate = geometry_source::once(
        &gate,
        "float(bfloat(gd)) / float(bfloat(metal::precise::sqrt(float(D))))",
        "float(bfloat(gd)) / metal::precise::sqrt(float(D))",
    )?;
    // torch SiLU reads the BF16 convolution result and rounds the activation
    // once.
    body = geometry_source::once(
        &body,
        "float(bfloat(yb * bsig(yb)))",
        "float(bfloat(yb >= 0.0f ? yb / (1.0f + metal::precise::exp(-yb)) : (yb * metal::precise::exp(yb)) / (1.0f + metal::precise::exp(yb))))",
    )?;
    Ok(format!(
        "#include <metal_stdlib>\nusing namespace metal;\ntypedef bfloat bfloat16_t;\n{}\n{}\n{}\n",
        geometry_source::function(original, "inline float bsig(")?,
        gate,
        body
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fields::Problem;

    fn config() -> Config {
        let mut c = crate::config::parse(
            include_bytes!("../tests/fixtures/native-dense.json"),
            &mut Problem::default(),
        )
        .unwrap();
        c.hidden = 5120;
        c.streams = 8;
        c
    }

    /// The geometry reaches both kernels and the two rounding-policy edits
    /// (upstream carries no test in the source half; this walk pins the text).
    #[test]
    fn the_geometry_specializes_both_ple_kernels() {
        let c = config();
        let text = source(&c).unwrap();
        for name in NAMES {
            assert!(text.contains(name), "missing {name}");
        }
        for line in [
            "constexpr int S = 8;",
            "constexpr int D = 5120;",
            &format!("constexpr int TAPS = {};", c.ple_conv),
            &format!("constexpr int DIL = {};", c.ngram),
        ] {
            assert!(text.contains(line), "missing {line}");
        }
        assert!(text.contains("float(bfloat(gd)) / metal::precise::sqrt(float(D))"));
        assert!(text.contains("metal::precise::exp(-yb)"));
        assert!(!text.contains("float(bfloat(yb * bsig(yb)))"));
        let mut bad = config();
        bad.ngram = 1;
        assert_eq!(source(&bad).err(), Some(PleError::Qwen4PleGeometry));
    }
}
