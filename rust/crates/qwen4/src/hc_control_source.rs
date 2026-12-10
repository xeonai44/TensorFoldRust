//! Planted contract faults transform actual HC output and accumulation
//! statements; production text is unchanged.
//!
//! Port of `zig/src/families/qwen4/hc_control_source.zig` (39 lines).

use tensorfold_flashnext::geometry_source::{self, HybridGeometrySourceChanged};

/// The planted fault (hc_control_source.zig:4 Control).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Control {
    Production,
    Nan,
    Repeat,
    Tail,
    Sums,
}

/// Why the transform refused: a statement or argument the text does not have
/// where it must, or the repeat pack's own refusal.
#[derive(Debug)]
pub enum ControlError {
    Geometry(HybridGeometrySourceChanged),
    Pack(crate::metal_control::ControlError),
}

impl std::fmt::Display for ControlError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ControlError::Geometry(_) => f.write_str("HybridGeometrySourceChanged"),
            ControlError::Pack(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for ControlError {}

impl From<HybridGeometrySourceChanged> for ControlError {
    fn from(e: HybridGeometrySourceChanged) -> Self {
        ControlError::Geometry(e)
    }
}

impl From<crate::metal_control::ControlError> for ControlError {
    fn from(e: crate::metal_control::ControlError) -> Self {
        ControlError::Pack(e)
    }
}

/// `text` with the planted fault of `control` (hc_control_source.zig:5
/// source); production text is returned unchanged.
///
/// # Errors
/// [`ControlError`] when a statement or argument is not exactly where it must
/// be.
pub fn source(text: &str, control: Control) -> Result<Vec<u8>, ControlError> {
    if control == Control::Production {
        return Ok(text.as_bytes().to_vec());
    }
    if control == Control::Sums {
        return Ok(geometry_source::once(
            text,
            "total += part[k][t];",
            "total = float(bfloat(total + part[k][t]));",
        )?
        .into_bytes());
    }
    let outputs = [
        ("SSP[(r * NT + j) * S + t]", "total"),
        (
            "NORMED[size_t(r) * W + e]",
            "bfloat((float(HN[size_t(r) * W + e]) * rv) * NW[e])",
        ),
        ("MIXED[size_t(r) * D + d]", "bfloat(total / float(S))"),
        ("A[i]", "bfloat(pf_bsilu(float(G[i])) * float(U[i]))"),
    ];
    let mut out = text.to_owned();
    for (index, (lhs, rhs)) in outputs.iter().enumerate() {
        let before = format!("{lhs} = {rhs};");
        let expr = match control {
            Control::Nan => format!("(isnan(float({rhs})) ? 0.0f : float({rhs}))"),
            Control::Repeat => format!("(float({rhs}) + float(TF_REPEAT))"),
            Control::Tail => (*rhs).to_owned(),
            Control::Production | Control::Sums => unreachable!("handled above"),
        };
        let typed = if index > 0 && control != Control::Tail {
            format!("bfloat({expr})")
        } else {
            expr
        };
        let after = format!(
            "{}{lhs} = {typed};",
            if control == Control::Tail {
                "if (false) "
            } else {
                ""
            }
        );
        out = geometry_source::once(&out, &before, &after)?;
    }
    if control == Control::Repeat {
        for arg in [
            "uint simdgroup_index_in_threadgroup [[",
            "uint2 pos [[",
            "uint i [[",
        ] {
            let count = out.matches(arg).count();
            let want = if arg.starts_with("uint2") { 2 } else { 1 };
            if count != want {
                return Err(ControlError::Geometry(HybridGeometrySourceChanged));
            }
            out = out.replace(
                arg,
                &format!("constant uint& TF_REPEAT [[buffer(31)]], {arg}"),
            );
        }
        return Ok(crate::metal_control::pack(&out)?.into_bytes());
    }
    Ok(out.into_bytes())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An HC kernel's body with the four output statements and the three
    /// arguments the planted faults edit.
    const TEXT: &str = "\
#include <metal_stdlib>
using namespace metal;
kernel void hc(uint simdgroup_index_in_threadgroup [[threadgroup_position]], uint2 pos [[thread_position]], uint2 pos [[threadgroup_position]], uint i [[thread_index]]) {
  SSP[(r * NT + j) * S + t] = total;
  NORMED[size_t(r) * W + e] = bfloat((float(HN[size_t(r) * W + e]) * rv) * NW[e]);
  MIXED[size_t(r) * D + d] = bfloat(total / float(S));
  A[i] = bfloat(pf_bsilu(float(G[i])) * float(U[i]));
  total += part[k][t];
}
";

    /// hc_control_source.zig carries no test; this pins the planted forms.
    #[test]
    fn every_control_plant_is_exactly_once_and_production_is_unchanged() {
        assert_eq!(source(TEXT, Control::Production).unwrap(), TEXT.as_bytes());
        let nan = String::from_utf8(source(TEXT, Control::Nan).unwrap()).unwrap();
        assert!(nan.contains("(isnan(float(total)) ? 0.0f : float(total))"));
        assert!(nan.contains("bfloat((isnan(float(bfloat(total / float(S)))) ? 0.0f : float(bfloat(total / float(S)))))"));
        let repeat = String::from_utf8(source(TEXT, Control::Repeat).unwrap()).unwrap();
        assert!(repeat.contains("TF_CONTROL.repeat"));
        assert!(repeat.contains("[[buffer(17)]]"));
        let tail = String::from_utf8(source(TEXT, Control::Tail).unwrap()).unwrap();
        assert!(tail.contains("if (false) SSP[(r * NT + j) * S + t] = total;"));
        let sums = String::from_utf8(source(TEXT, Control::Sums).unwrap()).unwrap();
        assert!(sums.contains("total = float(bfloat(total + part[k][t]));"));
        // a text missing a statement refuses
        assert!(source("nothing here", Control::Nan).is_err());
    }
}
