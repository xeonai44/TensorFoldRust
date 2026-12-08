//! Slotted addresses in the resident six-bit row kernels; all sums,
//! routing and rounding remain unchanged.
//!
//! Port of `zig/src/families/flashnext/fsr_xnew_source.zig` (36 lines):
//! the checked edits that bind the slot map and strides into the x-gate,
//! x-up and x-down kernels and reserve the route kernel's group.

use crate::fsr_source;

/// The xnew edit's refusal (upstream's `error.FsrXnewPatch`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FsrXnewPatch;

impl std::fmt::Display for FsrXnewPatch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("FsrXnewPatch")
    }
}

impl std::error::Error for FsrXnewPatch {}

fn once(text: &str, from: &str, to: &str) -> Result<String, FsrXnewPatch> {
    if text.matches(from).count() != 1 {
        return Err(FsrXnewPatch);
    }
    Ok(text.replacen(from, to, 1))
}

/// The edited source (upstream fsr_xnew_source.zig:7 patch).
pub fn patch(original: &str) -> Result<String, FsrXnewPatch> {
    if original.contains("FSR_MAP") {
        return Err(FsrXnewPatch);
    }
    let end = original.find("[[kernel]] void fz_dense8").ok_or(FsrXnewPatch)?;
    let mut text = original[..end].to_string();
    text = once(&text, "constant uint4& OWN [[buffer(17)]],", "constant uint4& OWN [[buffer(17)]], const device int* FSR_MAP [[buffer(18)]], constant uint* FSR_STRIDES [[buffer(19)]],")?;
    text = once(&text, "constant uint4& OWN [[buffer(10)]],", "constant uint4& OWN [[buffer(10)]], const device int* FSR_MAP [[buffer(11)]], constant uint* FSR_STRIDES [[buffer(12)]],")?;
    text = once(&text, "  const int row = int(tg.y) * 8", "  const size_t slot_id = shared ? 0 : size_t(FSR_MAP[e]);\n  const int row = int(tg.y) * 8")?;
    text = once(&text, "(shared ? 0 : e * N * WPR) +", "")?;
    // The removed prefix leaves the row expression, without changing any
    // floating-point operation.
    text = once(&text, "(shared ? 0 : e * N * KG) +", "")?;
    for (i, name) in ["GW", "GS", "GB", "UW", "US", "UB"].iter().enumerate() {
        text = once(
            &text,
            &format!(" : {name}) +"),
            &format!(" : {name} + slot_id * FSR_STRIDES[{i}]) +"),
        )?;
    }
    text = once(&text, "  const int d = int(tg.y) * 32", "  const size_t slot_id = shared ? 0 : size_t(FSR_MAP[e]);\n  const int d = int(tg.y) * 32")?;
    text = once(&text, "DW + e * D * WPR", "DW + slot_id * FSR_STRIDES[6]")?;
    text = once(&text, "(shared ? 0 : e * D * KG) +", "")?;
    for (i, name) in ["DS", "DB"].iter().enumerate() {
        text = once(
            &text,
            &format!(" : {name}) + g0"),
            &format!(" : {name} + slot_id * FSR_STRIDES[{}]) + g0", i + 7),
        )?;
    }
    text = fsr_source::reserve(&text, "[[kernel]] void fz_xgu(", 128).map_err(|_| FsrXnewPatch)?;
    text = fsr_source::reserve(&text, "[[kernel]] void fz_xdown(", 128).map_err(|_| FsrXnewPatch)?;
    let tail = fsr_source::reserve(&original[end..], "[[kernel]] void fz_route(", 512)
        .map_err(|_| FsrXnewPatch)?;
    Ok([text, tail].concat())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A source carrying each anchor exactly once, in the maintained order.
    fn original() -> String {
        let mut s = String::new();
        s.push_str("constant uint4& OWN [[buffer(17)]],\nconstant uint4& OWN [[buffer(10)]],\n");
        s.push_str("[[kernel]] void fz_xgu() {\n  const int row = int(tg.y) * 8;\n  a = (shared ? 0 : e * N * WPR) +;\n  b = (shared ? 0 : e * N * KG) +;\n");
        for name in ["GW", "GS", "GB", "UW", "US", "UB"] {
            s.push_str(&format!("  x = (shared ? 0 : 1 : {name}) +\n"));
        }
        s.push_str("  const int d = int(tg.y) * 32;\n  y = DW + e * D * WPR;\n  z = (shared ? 0 : e * D * KG) +;\n");
        for name in ["DS", "DB"] {
            s.push_str(&format!("  w = (x : {name}) + g0\n"));
        }
        s.push_str("}\n[[kernel]] void fz_xdown() { }\n[[kernel]] void fz_dense8() { }\n[[kernel]] void fz_route() { }\n");
        s
    }

    #[test]
    fn the_x_kernels_gain_the_slot_map_and_their_reservations() {
        let got = patch(&original()).unwrap();
        assert!(got.contains("FSR_MAP [[buffer(18)]]"));
        assert!(got.contains("FSR_MAP [[buffer(11)]]"));
        assert!(got.contains("slot_id = shared ? 0 : size_t(FSR_MAP[e]);"));
        assert!(got.contains("GW + slot_id * FSR_STRIDES[0]) +"));
        assert!(got.contains("UB + slot_id * FSR_STRIDES[5]) +"));
        assert!(got.contains("DS + slot_id * FSR_STRIDES[7]) + g0"));
        assert!(got.contains("[[max_total_threads_per_threadgroup(128)]] [[kernel]] void fz_xgu("));
        assert!(got.contains("[[max_total_threads_per_threadgroup(512)]] [[kernel]] void fz_route("));
        // an already patched source refuses
        assert_eq!(patch(&got).err(), Some(FsrXnewPatch));
        // a moved anchor refuses
        assert_eq!(patch("nothing").err(), Some(FsrXnewPatch));
    }
}
