//! Contract faults edit the generated production recurrence, including its
//! real state stores.
//!
//! Port of `zig/src/families/qwen4/gdn_control_source.zig` (78 lines): the
//! CUDA and Metal control-source variants the GDN contract tests compile
//! beside the production kernel.

use crate::metal_control;
use tensorfold_flashnext::geometry_source as edit;

/// The control variants (upstream gdn_control_source.zig:4 Control; the
/// order is the `values()` walk the CUDA names ride).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Control {
    Production,
    Nan,
    Repeat,
    Tail,
    Sums,
}

/// The four CUDA control kernels' names (upstream gdn_control_source.zig:5
/// cuda_names).
pub const CUDA_NAMES: [&str; 4] = [
    "qwen4_gdn_chain_bad_nan",
    "qwen4_gdn_chain_bad_repeat",
    "qwen4_gdn_chain_bad_tail",
    "qwen4_gdn_chain_bad_sums",
];

/// The CUDA source with the production kernel plus the four controls
/// (upstream gdn_control_source.zig:6 cuda).
pub fn cuda(production: &str) -> Result<String, metal_control::ControlError> {
    let original = edit::function(production, "qwen4_gdn_chain(")?;
    let mut pieces: Vec<String> = vec![production.to_string(), "\n#include <cuda_fp16.h>\n".into()];
    for (i, name) in CUDA_NAMES.iter().enumerate() {
        let control = [Control::Nan, Control::Repeat, Control::Tail, Control::Sums][i];
        let mut text = edit::once(original, "qwen4_gdn_chain(", &format!("{name}("))?;
        text = edit::once(
            &text,
            "unsigned long long STATE_STRIDE) {",
            "unsigned long long STATE_STRIDE, int TF_REPEAT) {",
        )?;
        let readout = "out[(size_t)r * NV * DV + hv * DV + t] = __float2bfloat16_rn(o);";
        let state = "state_out[(size_t)r * STATE_STRIDE + sbase + (size_t)(warp * 4 + j) * DK + lane * 4 + i] = s[j][i];";
        match control {
            Control::Nan => {
                text = edit::once(&text, readout, "out[(size_t)r * NV * DV + hv * DV + t] = __float2bfloat16_rn(isnan(o) ? 0.0f : o);")?;
                text = edit::once(&text, state, "state_out[(size_t)r * STATE_STRIDE + sbase + (size_t)(warp * 4 + j) * DK + lane * 4 + i] = isnan(s[j][i]) ? 0.0f : s[j][i];")?;
            }
            Control::Repeat => {
                text = edit::once(&text, readout, "out[(size_t)r * NV * DV + hv * DV + t] = __float2bfloat16_rn(o + float(TF_REPEAT));")?;
                text = edit::once(&text, state, "state_out[(size_t)r * STATE_STRIDE + sbase + (size_t)(warp * 4 + j) * DK + lane * 4 + i] = s[j][i] + float(TF_REPEAT);")?;
            }
            Control::Tail => {
                text = edit::once(&text, readout, &format!("if (false) {readout}"))?;
                text = edit::once(&text, state, &format!("if (false) {state}"))?;
            }
            Control::Sums => {
                if text.matches("ss = warp_sum(ss);").count() != 2 {
                    return Err(metal_control::ControlError::Qwen4ControlSourceChanged);
                }
                text = text.replace(
                    "ss = warp_sum(ss);",
                    "ss = __half2float(__float2half_rn(warp_sum(ss)));",
                );
            }
            Control::Production => unreachable!("the CUDA controls start at Nan"),
        }
        pieces.push(format!("\n{text}\n"));
    }
    Ok(pieces.concat())
}

/// The Metal source with one control (upstream gdn_control_source.zig:43
/// metal).
pub fn metal(text: &str, control: Control) -> Result<String, metal_control::ControlError> {
    if control == Control::Production {
        return Ok(text.to_string());
    }
    if control == Control::Sums {
        let before = "ss = simd_sum(ss);";
        if text.matches(before).count() != 2 {
            return Err(metal_control::ControlError::Qwen4ControlSourceChanged);
        }
        return Ok(text.replace(before, "ss = float(half(simd_sum(ss)));"));
    }
    let mut out = text.to_string();
    let repeat = if control == Control::Repeat {
        "TF_REPEAT"
    } else {
        "0"
    };
    let tail_marker = "CSO[size_t(r) * (STATE_STRIDE ? STATE_STRIDE / 2 : (TAPS - 1) * C) + q * C + c] = ";
    let ts = out
        .find(tail_marker)
        .ok_or(metal_control::ControlError::Qwen4ControlSourceChanged)?;
    let te = out[ts..]
        .find(';')
        .map(|i| ts + i)
        .ok_or(metal_control::ControlError::Qwen4ControlSourceChanged)?
        + 1;
    let tail_expr = out[ts + tail_marker.len()..te - 1].to_string();
    let tail_replacement = if control == Control::Tail {
        format!("if (false) {}", &out[ts..te])
    } else {
        format!("{tail_marker}bfloat(qwen4_gdn_control(float({tail_expr}), {repeat}));")
    };
    out = edit::once(&out, &out[ts..te], &tail_replacement)?;
    let marker = "OUT[r * NV * DV + hv * DV + d] = ";
    let start = out
        .find(marker)
        .ok_or(metal_control::ControlError::Qwen4ControlSourceChanged)?;
    let end = out[start..]
        .find(';')
        .map(|i| start + i)
        .ok_or(metal_control::ControlError::Qwen4ControlSourceChanged)?
        + 1;
    let expr = out[start + marker.len()..end - 1].to_string();
    let replacement = if control == Control::Tail {
        format!("if (false) {}", &out[start..end])
    } else {
        format!("{marker}bfloat(qwen4_gdn_control(float({expr}), {repeat}));")
    };
    out = edit::once(&out, &out[start..end], &replacement)?;
    let state = "float4(state[j][0], state[j][1], state[j][2], state[j][3])";
    if out.matches(state).count() != 2 {
        return Err(metal_control::ControlError::Qwen4ControlSourceChanged);
    }
    if control == Control::Tail {
        out = edit::once(
            &out,
            "for (int j = 0; j < RPS; j++) SO4[",
            "for (int j = 0; j < RPS; j++) if (false) SO4[",
        )?;
    } else {
        let changed = format!(
            "float4(qwen4_gdn_control(state[j][0],{repeat}), qwen4_gdn_control(state[j][1],{repeat}), qwen4_gdn_control(state[j][2],{repeat}), qwen4_gdn_control(state[j][3],{repeat}))"
        );
        out = out.replace(state, &changed);
        if control == Control::Repeat {
            out = edit::once(
                &out,
                "uint t [[thread_index_in_threadgroup]]",
                "constant uint& TF_REPEAT [[buffer(31)]], uint t [[thread_index_in_threadgroup]]",
            )?;
        }
        let helper = if control == Control::Nan {
            "inline float qwen4_gdn_control(float x, uint r) {return isnan(x) ? 0.0f : x;}\n"
        } else {
            "inline float qwen4_gdn_control(float x, uint r) {return x + float(r);}\n"
        };
        out = edit::once(&out, "using namespace metal;\n", &format!("using namespace metal;\n{helper}"))?;
    }
    if control == Control::Repeat {
        metal_control::pack(&out)
    } else {
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A minimal production CUDA kernel carrying every marker the walk
    /// edits, exactly once.
    const PRODUCTION: &str = "void qwen4_gdn_chain(float* out, unsigned long long STATE_STRIDE) {\n  out[(size_t)r * NV * DV + hv * DV + t] = __float2bfloat16_rn(o);\n  state_out[(size_t)r * STATE_STRIDE + sbase + (size_t)(warp * 4 + j) * DK + lane * 4 + i] = s[j][i];\n  ss = warp_sum(ss);\n  ss = warp_sum(ss);\n}\n";

    #[test]
    fn the_cuda_controls_edit_the_production_recurrence_once_each() {
        let source = cuda(PRODUCTION).unwrap();
        // the production kernel and the four controls ride out
        assert!(source.contains("qwen4_gdn_chain("));
        for name in CUDA_NAMES {
            assert_eq!(source.matches(name).count(), 1, "{name}");
        }
        // the nan control flushes both the readout and the real state store
        assert!(source.contains("isnan(o) ? 0.0f : o"));
        assert!(source.contains("isnan(s[j][i]) ? 0.0f : s[j][i]"));
        // the repeat control adds the argument and the repeat
        assert!(source.contains("int TF_REPEAT"));
        assert!(source.contains("o + float(TF_REPEAT)"));
        // the tail control disables the stores
        assert!(source.contains("if (false) out[(size_t)r * NV * DV"));
        // the sums control rounds each warp sum to half
        assert!(source.contains("__half2float(__float2half_rn(warp_sum(ss)))"));
        // a source missing a marker refuses
        assert!(cuda("void qwen4_gdn_chain() {}").is_err());
    }

    #[test]
    fn probe_steps() {
        let text = "using namespace metal;\nkernel void f(device float* OUT, uint t [[thread_index_in_threadgroup]]) {\nCSO[size_t(r) * (STATE_STRIDE ? STATE_STRIDE / 2 : (TAPS - 1) * C) + q * C + c] = tail;\nOUT[r * NV * DV + hv * DV + d] = o;\nfloat4(state[j][0], state[j][1], state[j][2], state[j][3]);\nfloat4(state[j][0], state[j][1], state[j][2], state[j][3]);\nss = simd_sum(ss);\nss = simd_sum(ss);\nfor (int j = 0; j < RPS; j++) SO4[j] = state[j];\n}\n";
        let tail_marker = "CSO[size_t(r) * (STATE_STRIDE ? STATE_STRIDE / 2 : (TAPS - 1) * C) + q * C + c] = ";
        let ts = text.find(tail_marker).unwrap();
        let te = text[ts..].find(';').map(|i| ts + i).unwrap() + 1;
        eprintln!("ts {ts} te {te} region {:?} count {}", &text[ts..te], text.matches(&text[ts..te]).count());
        let marker = "OUT[r * NV * DV + hv * DV + d] = ";
        let start = text.find(marker).unwrap();
        let end = text[start..].find(';').map(|i| start + i).unwrap() + 1;
        eprintln!("start {start} end {end} region {:?} count {}", &text[start..end], text.matches(&text[start..end]).count());
        let state = "float4(state[j][0], state[j][1], state[j][2], state[j][3])";
        eprintln!("state count {}", text.matches(state).count());
    }

    #[test]
    fn the_metal_controls_edit_the_stores_and_the_state_vector() {
        let text = "using namespace metal;\nkernel void f(device float* OUT, uint t [[thread_index_in_threadgroup]]) {\nCSO[size_t(r) * (STATE_STRIDE ? STATE_STRIDE / 2 : (TAPS - 1) * C) + q * C + c] = tail;\nOUT[r * NV * DV + hv * DV + d] = o;\nfloat4(state[j][0], state[j][1], state[j][2], state[j][3]);\nfloat4(state[j][0], state[j][1], state[j][2], state[j][3]);\nss = simd_sum(ss);\nss = simd_sum(ss);\nfor (int j = 0; j < RPS; j++) SO4[j] = state[j];\n}\n";
        // production: unchanged
        assert_eq!(metal(text, Control::Production).unwrap(), text);
        // nan: the helper flushes, the state vector wraps
        let nan = metal(text, Control::Nan).unwrap();
        assert!(nan.contains("isnan(x) ? 0.0f : x"));
        assert!(nan.contains("qwen4_gdn_control(state[j][0],0)"));
        // repeat: the argument and the control pack
        let repeat = metal(text, Control::Repeat).unwrap();
        // the packed control renamed the production argument
        assert!(repeat.contains("TF_CONTROL.repeat"));
        assert!(repeat.contains("Qwen4Control"));
        // tail: the stores disabled
        let tail = metal(text, Control::Tail).unwrap();
        assert!(tail.contains("if (false) OUT["));
        // sums: the half-rounded simd sum
        let sums = metal(text, Control::Sums).unwrap();
        assert!(sums.contains("ss = float(half(simd_sum(ss)));"));
        // a source missing a marker refuses
        assert!(metal("nothing", Control::Nan).is_err());
    }
}
