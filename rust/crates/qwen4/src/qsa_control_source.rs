//! Frontend faults edit actual QSA normalization, rotary output and pooling
//! stores.
//!
//! Port of `zig/src/families/qwen4/qsa_control_source.zig` (94 lines).

use tensorfold_flashnext::geometry_source::{self, HybridGeometrySourceChanged};

/// The planted fault (qsa_control_source.zig:4 Control).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Control {
    Production,
    Nan,
    Repeat,
    Tail,
    Sums,
}

/// Why a fault transform refused: the geometry edit's refusal, the repeat
/// pack's, or a selection asked for sums (it has none).
#[derive(Debug)]
pub enum Error {
    Geometry(HybridGeometrySourceChanged),
    Pack(crate::metal_control::ControlError),
    SelectionHasNoSums,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Geometry(_) => f.write_str("HybridGeometrySourceChanged"),
            Error::Pack(e) => e.fmt(f),
            Error::SelectionHasNoSums => f.write_str("QsaSelectionHasNoSums"),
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

/// The repeat argument inserted before a kernel's simdgroup index.
const REPEAT: &str = "constant uint& TF_REPEAT [[buffer(31)]], ";

/// The QSA frontend with `control`'s fault (qsa_control_source.zig:5
/// frontend); production is unchanged.
///
/// # Errors
/// [`Error`] when a marker or function is not exactly where it must be.
pub fn frontend(production: &str, control: Control) -> Result<String, Error> {
    if control == Control::Production {
        return Ok(production.to_owned());
    }
    let mut text = production.to_owned();
    if control == Control::Sums {
        if text.matches("simd_sum(x * x)").count() != 2 {
            return Err(Error::Geometry(HybridGeometrySourceChanged));
        }
        return Ok(text.replace("simd_sum(x * x)", "float(half(simd_sum(x * x)))"));
    }
    for marker in [
        "Q[(r * NQ + head) * HD + d]",
        "IQ[(r * NI + head - NQ - NKV) * IHD + d]",
        "Kout[(r * NKV + head - NQ) * HD + d]",
        "OUT[j * DI + d]",
    ] {
        let before = format!("{marker} = bfloat(out);");
        let after = if control == Control::Tail {
            format!("{{ if (false) {before} }}")
        } else {
            format!(
                "{marker} = bfloat(qwen4_qsa_control(out, {}));",
                if control == Control::Repeat {
                    "TF_REPEAT"
                } else {
                    "0"
                }
            )
        };
        text = geometry_source::once(&text, &before, &after)?;
    }
    if control == Control::Repeat {
        for name in ["qwen4_attn_prep(", "qwen4_idx_pool("] {
            let original = geometry_source::function(&text, name)?.to_owned();
            let changed = geometry_source::once(
                &original,
                "uint simdgroup_index_in_threadgroup [[",
                &format!("{REPEAT}uint simdgroup_index_in_threadgroup [["),
            )?;
            text = geometry_source::once(&text, &original, &changed)?;
        }
    }
    if control != Control::Tail {
        let helper = if control == Control::Nan {
            "inline float qwen4_qsa_control(float x, uint r) { return isnan(x) ? 0.0f : x; }\n"
        } else {
            "inline float qwen4_qsa_control(float x, uint r) { return x + float(r); }\n"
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

/// The scores kernel's fault (qsa_control_source.zig:34 scores).
///
/// # Errors
/// [`Error`] when a marker is not exactly where it must be.
pub fn scores(production: &str, control: Control) -> Result<String, Error> {
    if control == Control::Production {
        return Ok(production.to_owned());
    }
    if control == Control::Sums {
        return Ok(geometry_source::once(
            production,
            "dot = fma(float(qh[i]), p[i], dot);",
            "dot = float(half(fma(float(qh[i]), p[i], dot)));",
        )?);
    }
    let before = "SC[size_t(r) * nb + b] = s / metal::precise::sqrt(float(DI));";
    let after = match control {
        Control::Nan => {
            "SC[size_t(r) * nb + b] = isfinite(s) ? s / metal::precise::sqrt(float(DI)) : 0.0f;"
        }
        Control::Repeat => {
            "SC[size_t(r) * nb + b] = s / metal::precise::sqrt(float(DI)) + float(TF_REPEAT);"
        }
        Control::Tail => {
            "{ if (false) SC[size_t(r) * nb + b] = s / metal::precise::sqrt(float(DI)); }"
        }
        Control::Production | Control::Sums => unreachable!("handled above"),
    };
    let mut text = geometry_source::once(production, before, after)?;
    if control == Control::Repeat {
        let original = geometry_source::function(&text, "void qwen4_idx_scores(")?.to_owned();
        let changed = geometry_source::once(
            &original,
            "uint simdgroup_index_in_threadgroup [[",
            &format!("{REPEAT}uint simdgroup_index_in_threadgroup [["),
        )?;
        text = geometry_source::once(&text, &original, &changed)?;
        return Ok(crate::metal_control::pack(&text)?);
    }
    Ok(text)
}

/// The selection kernel's fault (qsa_control_source.zig:57 selection).
///
/// # Errors
/// [`Error::SelectionHasNoSums`] for sums, or a marker's refusal.
pub fn selection(production: &str, control: Control) -> Result<String, Error> {
    if control == Control::Production {
        return Ok(production.to_owned());
    }
    if control == Control::Sums {
        return Err(Error::SelectionHasNoSums);
    }
    if control == Control::Nan {
        return Ok(geometry_source::once(
            production,
            "uint b = as_type<uint>(v);",
            "if (isnan(v)) return 0u; uint b = as_type<uint>(v);",
        )?);
    }
    if control == Control::Tail {
        return Ok(geometry_source::once(
            production,
            "keys[RATIO * TOP + (k - RATIO * nb)] = k;",
            "if (false) keys[RATIO * TOP + (k - RATIO * nb)] = k;",
        )?);
    }
    let mut text = production.to_owned();
    for (from, to) in [
        (
            "keys[out * RATIO + j] = RATIO * (cid[i]) + j;",
            "keys[out * RATIO + j] = RATIO * (cid[i]) + j + int(TF_REPEAT);",
        ),
        (
            "keys[out * RATIO + j] = RATIO * (i) + j;",
            "keys[out * RATIO + j] = RATIO * (i) + j + int(TF_REPEAT);",
        ),
        (
            "keys[RATIO * TOP + (k - RATIO * nb)] = k;",
            "keys[RATIO * TOP + (k - RATIO * nb)] = k + int(TF_REPEAT);",
        ),
    ] {
        text = geometry_source::once(&text, from, to)?;
    }
    let original = geometry_source::function(&text, "void qwen4_idx_select(")?.to_owned();
    let changed = geometry_source::once(
        &original,
        "uint simdgroup_index_in_threadgroup [[",
        &format!("{REPEAT}uint simdgroup_index_in_threadgroup [["),
    )?;
    let text = geometry_source::once(&text, &original, &changed)?;
    Ok(crate::metal_control::pack(&text)?)
}

/// The attention merge's fault (qsa_control_source.zig:76 attention).
///
/// # Errors
/// [`Error`] when a marker or function is not exactly where it must be.
pub fn attention(production: &str, control: Control) -> Result<String, Error> {
    if control == Control::Production {
        return Ok(production.to_owned());
    }
    if control == Control::Sums {
        return Ok(geometry_source::once(
            production,
            "o[i] = fma(e, float(vb[key + i]), o[i] * f);",
            "o[i] = float(half(fma(e, float(vb[key + i]), o[i] * f)));",
        )?);
    }
    let before = "OUT[(size_t(r) * H + h) * D + d] = bfloat(acc / total);";
    let after = match control {
        Control::Nan => {
            "OUT[(size_t(r) * H + h) * D + d] = bfloat(isnan(acc) ? 0.0f : acc / total);"
        }
        Control::Repeat => {
            "OUT[(size_t(r) * H + h) * D + d] = bfloat(acc / total + float(TF_REPEAT));"
        }
        Control::Tail => "if (d != D - 1) OUT[(size_t(r) * H + h) * D + d] = bfloat(acc / total);",
        Control::Production | Control::Sums => unreachable!("handled above"),
    };
    let text = geometry_source::once(production, before, after)?;
    if control != Control::Repeat {
        return Ok(text);
    }
    let original = geometry_source::function(&text, "void qwen4_attn_merge(")?.to_owned();
    let changed = geometry_source::once(
        &original,
        "uint3 thread_position_in_threadgroup [[",
        &format!("{REPEAT}uint3 thread_position_in_threadgroup [["),
    )?;
    let text = geometry_source::once(&text, &original, &changed)?;
    Ok(crate::metal_control::pack(&text)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A QSA-like production text with every marker, function and reduction
    /// the faults edit (the real generator's source is not ported).
    const TEXT: &str = "\
#include <metal_stdlib>
using namespace metal;
inline float qwen4_attn_prep(float x, uint simdgroup_index_in_threadgroup [[threadgroup_position]]) { return x; }
inline float qwen4_idx_pool(float x, uint simdgroup_index_in_threadgroup [[threadgroup_position]]) { return x; }
void qwen4_idx_scores(uint simdgroup_index_in_threadgroup [[x]]) {
  dot = fma(float(qh[i]), p[i], dot);
  SC[size_t(r) * nb + b] = s / metal::precise::sqrt(float(DI));
}
void qwen4_idx_select(uint simdgroup_index_in_threadgroup [[x]]) {
  uint b = as_type<uint>(v);
  keys[out * RATIO + j] = RATIO * (cid[i]) + j;
  keys[out * RATIO + j] = RATIO * (i) + j;
  keys[RATIO * TOP + (k - RATIO * nb)] = k;
}
void qwen4_attn_merge(uint3 thread_position_in_threadgroup [[x]]) {
  o[i] = fma(e, float(vb[key + i]), o[i] * f);
  OUT[(size_t(r) * H + h) * D + d] = bfloat(acc / total);
  Q[(r * NQ + head) * HD + d] = bfloat(out);
  IQ[(r * NI + head - NQ - NKV) * IHD + d] = bfloat(out);
  Kout[(r * NKV + head - NQ) * HD + d] = bfloat(out);
  OUT[j * DI + d] = bfloat(out);
  float a = simd_sum(x * x);
  float b2 = simd_sum(x * x);
}
";

    /// qsa_control_source.zig carries no test file; this pins every fault.
    #[test]
    fn every_qsa_fault_changes_exactly_its_forms() {
        for (production, apply) in [
            (TEXT, frontend as fn(&str, Control) -> Result<String, Error>),
            (TEXT, scores),
            (TEXT, selection),
            (TEXT, attention),
        ] {
            assert_eq!(apply(production, Control::Production).unwrap(), production);
            let nan = apply(production, Control::Nan).unwrap();
            assert!(
                nan.contains("qwen4_qsa_control")
                    || nan.contains("isnan")
                    || nan.contains("isfinite")
            );
            let tail = apply(production, Control::Tail).unwrap();
            assert!(tail.contains("if (false)") || tail.contains("d != D - 1"));
            let _ = apply(production, Control::Repeat).unwrap();
        }
        assert!(matches!(
            selection(TEXT, Control::Sums),
            Err(Error::SelectionHasNoSums)
        ));
        assert!(frontend("nothing here", Control::Nan).is_err());
    }
}
