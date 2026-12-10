//! Fault variants change actual gate and convolution stores or their real
//! native reductions.
//!
//! Port of `zig/src/families/qwen4/ple_control_source.zig`'s Metal half
//! (`stores`, `metal`). The CUDA half waits on CUDA hardware.

use tensorfold_flashnext::geometry_source::{self, HybridGeometrySourceChanged};

/// The fault names, gate then convolution per control
/// (ple_control_source.zig:4 names).
pub const NAMES: [&str; 8] = [
    "qwen4_ple_gate_bad_nan",
    "qwen4_ple_conv_bad_nan",
    "qwen4_ple_gate_bad_repeat",
    "qwen4_ple_conv_bad_repeat",
    "qwen4_ple_gate_bad_tail",
    "qwen4_ple_conv_bad_tail",
    "qwen4_ple_gate_bad_sums",
    "qwen4_ple_conv_bad_sums",
];

/// The planted fault (ple_control_source.zig:3 Control).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Control {
    Production,
    Nan,
    Repeat,
    Tail,
    Sums,
}

/// Why a fault transform refused: the geometry edit's refusal or the repeat
/// pack's.
#[derive(Debug)]
pub enum Error {
    Geometry(HybridGeometrySourceChanged),
    Pack(crate::metal_control::ControlError),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Geometry(_) => f.write_str("HybridGeometrySourceChanged"),
            Error::Pack(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for Error {}

impl From<HybridGeometrySourceChanged> for Error {
    fn from(e: HybridGeometrySourceChanged) -> Self {
        Error::Geometry(e)
    }
}

impl From<crate::metal_control::ControlError> for Error {
    fn from(e: crate::metal_control::ControlError) -> Self {
        Error::Pack(e)
    }
}

/// One store statement at `marker` transformed by `control`
/// (ple_control_source.zig:6 stores).
fn stores(
    text: &str,
    marker: &str,
    control: Control,
    use_cuda: bool,
) -> Result<String, HybridGeometrySourceChanged> {
    let start = text.find(marker).ok_or(HybridGeometrySourceChanged)?;
    let end = start + text[start..].find(';').ok_or(HybridGeometrySourceChanged)? + 1;
    let eq = start
        + text[start..]
            .find(" = ")
            .ok_or(HybridGeometrySourceChanged)?
        + 3;
    if eq >= end {
        return Err(HybridGeometrySourceChanged);
    }
    let replacement = if control == Control::Tail {
        format!("if (false) {}", &text[start..end])
    } else {
        format!(
            "{}{}(qwen4_ple_control({}({}), {}));",
            &text[start..eq],
            if use_cuda {
                "__float2bfloat16_rn"
            } else {
                "bfloat"
            },
            if use_cuda { "bf" } else { "float" },
            &text[eq..end - 1],
            if control == Control::Repeat {
                "TF_REPEAT"
            } else {
                "0"
            }
        )
    };
    geometry_source::once(text, &text[start..end], &replacement)
}

/// The Metal kernel with `control`'s planted fault (ple_control_source.zig:14
/// metal); production text is returned unchanged.
///
/// # Errors
/// [`Error`] when a marker, argument or reduction is not exactly where it
/// must be.
pub fn metal(production: &str, control: Control) -> Result<String, Error> {
    if control == Control::Production {
        return Ok(production.to_owned());
    }
    let mut text = production.to_owned();
    if control == Control::Sums {
        for v in ["sk", "sq", "dot", "sc"] {
            text = geometry_source::once(
                &text,
                &format!("simd_sum({v})"),
                &format!("float(half(simd_sum({v})))"),
            )?;
        }
        return Ok(text);
    }
    for marker in [
        "GATED[size_t(r) * W + e]",
        "NORMED[size_t(r) * W + e]",
        "HOUT[at]",
    ] {
        text = stores(&text, marker, control, false)?;
    }
    if control == Control::Repeat {
        text = geometry_source::once(
            &text,
            "const constant float* eps [[buffer(5)]],",
            "const constant float* eps [[buffer(5)]], constant uint& TF_REPEAT [[buffer(31)]],",
        )?;
        text = geometry_source::once(
            &text,
            "uint3 thread_position_in_grid [[thread_position_in_grid]]",
            "constant uint& TF_REPEAT [[buffer(31)]], uint3 thread_position_in_grid [[thread_position_in_grid]]",
        )?;
    }
    if control != Control::Tail {
        let helper = if control == Control::Nan {
            "inline float qwen4_ple_control(float x, uint r) { return isnan(x) ? 0.0f : x; }\n"
        } else {
            "inline float qwen4_ple_control(float x, uint r) { return x + float(r); }\n"
        };
        text = geometry_source::once(
            &text,
            "using namespace metal;\n",
            &format!("using namespace metal;\n{helper}"),
        )?;
    }
    if control == Control::Repeat {
        return Ok(crate::metal_control::pack(&text)?);
    }
    Ok(text)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A PLE kernel body with the three stores, the two repeat arguments and
    /// the four reductions the faults edit.
    const TEXT: &str = "\
#include <metal_stdlib>
using namespace metal;
kernel void ple(const constant float* eps [[buffer(5)]], uint3 thread_position_in_grid [[thread_position_in_grid]]) {
  GATED[size_t(r) * W + e] = g;
  NORMED[size_t(r) * W + e] = nw;
  HOUT[at] = hv;
  float sk = simd_sum(sk);
  float sq = simd_sum(sq);
  float dot = simd_sum(dot);
  float sc = simd_sum(sc);
}
";

    /// ple_control_source.zig carries no test; this pins every Metal fault.
    #[test]
    fn every_metal_fault_changes_exactly_its_forms() {
        assert_eq!(metal(TEXT, Control::Production).unwrap(), TEXT);
        let nan = metal(TEXT, Control::Nan).unwrap();
        assert!(nan.contains("bfloat(qwen4_ple_control(float(g), 0))"));
        assert!(nan.contains("isnan(x) ? 0.0f : x"));
        let repeat = metal(TEXT, Control::Repeat).unwrap();
        assert!(repeat.contains("TF_CONTROL.repeat"));
        assert!(repeat.contains("[[buffer(17)]]"));
        let tail = metal(TEXT, Control::Tail).unwrap();
        assert!(tail.contains("if (false) GATED[size_t(r) * W + e] = g;"));
        let sums = metal(TEXT, Control::Sums).unwrap();
        for v in ["sk", "sq", "dot", "sc"] {
            assert!(sums.contains(&format!("float(half(simd_sum({v})))")));
        }
        // a text without a marker refuses
        assert!(metal("nothing here", Control::Nan).is_err());
    }
}
