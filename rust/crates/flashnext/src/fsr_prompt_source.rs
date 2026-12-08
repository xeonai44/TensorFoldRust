//! Address-only variants of the existing expert prompt kernels, with
//! their tensor arithmetic unchanged.
//!
//! Port of `zig/src/families/flashnext/fsr_prompt_source.zig` (53 lines).

use crate::fsr_source;

/// The prompt edit's refusal (upstream's `error.FsrPromptPatch`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FsrPromptPatch;

impl std::fmt::Display for FsrPromptPatch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("FsrPromptPatch")
    }
}

impl std::error::Error for FsrPromptPatch {}

fn replace(text: &str, from: &str, to: &str, count: usize) -> Result<String, FsrPromptPatch> {
    if text.matches(from).count() != count {
        return Err(FsrPromptPatch);
    }
    Ok(text.replace(from, to))
}

/// Bind only a named gather entry; the complete library also contains
/// unrelated dense and attention kernels (upstream fsr_prompt_source.zig:9
/// kernel).
fn kernel(text: &str, name: &str) -> Result<String, FsrPromptPatch> {
    let marker = format!("[[kernel]] void {name}(");
    if text.matches(&marker).count() != 1 {
        return Err(FsrPromptPatch);
    }
    let attributed =
        fsr_source::reserve(text, &marker, 128).map_err(|_| FsrPromptPatch)?;
    let start = attributed.find(&marker).expect("counted once");
    let open = attributed[start..]
        .find('{')
        .map(|i| start + i)
        .ok_or(FsrPromptPatch)?;
    // the matching close
    let bytes = attributed.as_bytes();
    let mut level: usize = 1;
    let mut end = None;
    for (i, ch) in bytes.iter().enumerate().skip(open + 1) {
        match ch {
            b'{' => level += 1,
            b'}' => level -= 1,
            _ => {}
        }
        if level == 0 {
            end = Some(i + 1);
            break;
        }
    }
    let end = end.ok_or(FsrPromptPatch)?;
    const PARAMETER: &str = "uint sg [[simdgroup_index_in_threadgroup]]";
    const BINDING: &str = "const device int* FSR_MAP [[buffer(27)]], constant uint* FSR_STRIDES [[buffer(28)]], uint sg [[simdgroup_index_in_threadgroup]]";
    let part = replace(&attributed[start..end], PARAMETER, BINDING, 1)?;
    Ok([&attributed[..start], &part, &attributed[end..]].concat())
}

/// The prompt kernels rewritten onto the slot map (the `wide` variant picks
/// the nax word kernels' set) (upstream fsr_prompt_source.zig:19 patch).
pub fn patch(original: &str, wide: bool) -> Result<String, FsrPromptPatch> {
    if original.contains("FSR_MAP") {
        return Err(FsrPromptPatch);
    }
    const MARKER: &str = "// y[r] = x[r] W_e^T for rows sorted";
    let at = original.find(MARKER).ok_or(FsrPromptPatch)?;
    let mut text = original[at..].to_string();
    text = replace(
        &text,
        "uint3 tg, uint sg, uint lane)",
        "uint3 tg, uint sg, uint lane, const device int* FSR_MAP, constant uint* FSR_STRIDES)",
        2,
    )?;
    text = replace(
        &text,
        "tile, tg, sg, lane);",
        "tile, tg, sg, lane, FSR_MAP, FSR_STRIDES);",
        if wide { 1 } else { 3 },
    )?;
    text = replace(
        &text,
        "tile_g, tile_u, tg, sg, lane);",
        "tile_g, tile_u, tg, sg, lane, FSR_MAP, FSR_STRIDES);",
        if wide { 1 } else { 2 },
    )?;
    const ROW: &str = "  const long wrow = long(expert) * N + min(col + t / 2, N - 1);";
    const GATHER: &str = "  const long wrow = long(min(col + t / 2, N - 1));\n  const size_t slot = size_t(FSR_MAP[expert]);\n  W += slot * FSR_STRIDES[0]; S += slot * FSR_STRIDES[1]; B += slot * FSR_STRIDES[2];";
    let gu = if wide {
        "  const long wrow = long(min(col + t / 2, N - 1));\n  const size_t slot = size_t(FSR_MAP[expert]);\n  WG_ += slot * FSR_STRIDES[0]; SG += slot * FSR_STRIDES[1]; BG += slot * FSR_STRIDES[2];\n  WU += slot * FSR_STRIDES[3]; SU += slot * FSR_STRIDES[4]; BU += slot * FSR_STRIDES[5];"
    } else {
        "  const long wrow = long(min(col + t / 2, N - 1));\n  const size_t slot = size_t(FSR_MAP[expert]);\n  WG += slot * FSR_STRIDES[0]; SG += slot * FSR_STRIDES[1]; BG += slot * FSR_STRIDES[2];\n  WU += slot * FSR_STRIDES[3]; SU += slot * FSR_STRIDES[4]; BU += slot * FSR_STRIDES[5];"
    };
    if text.matches(ROW).count() != 2 {
        return Err(FsrPromptPatch);
    }
    let first = text.find(ROW).expect("counted twice");
    text = [&text[..first], GATHER, &text[first + ROW.len()..]].concat();
    text = replace(&text, ROW, gu, 1)?;
    let names: &[&str] = if wide {
        &["tf_gather_qmmw_nax_##BM", "tf_gather_guw_nax_##BM"]
    } else {
        &[
            "tf_gather_qmm6_nax_32",
            "tf_gather_qmm6_nax_64",
            "tf_gather_qmm6_nax_128",
            "tf_gather_gu6_nax_32",
            "tf_gather_gu6_nax_64",
        ]
    };
    for name in names {
        text = kernel(&text, name)?;
    }
    Ok([&original[..at], &text].concat())
}

#[cfg(test)]
mod tests {
    use super::*;

    const NAMES: [&str; 5] = [
        "tf_gather_qmm6_nax_32",
        "tf_gather_qmm6_nax_64",
        "tf_gather_qmm6_nax_128",
        "tf_gather_gu6_nax_32",
        "tf_gather_gu6_nax_64",
    ];

    /// An anchor-complete source for the narrow variant.
    fn original() -> String {
        let mut s = String::new();
        s.push_str("// y[r] = x[r] W_e^T for rows sorted\n");
        s.push_str("void a(uint3 tg, uint sg, uint lane) { tile, tg, sg, lane); }\n");
        s.push_str("void b(uint3 tg, uint sg, uint lane) { tile_g, tile_u, tg, sg, lane); }\n");
        s.push_str("tile, tg, sg, lane);\ntile, tg, sg, lane);\ntile_g, tile_u, tg, sg, lane);\n");
        for _ in 0..2 {
            s.push_str("  const long wrow = long(expert) * N + min(col + t / 2, N - 1);\n");
        }
        for name in NAMES {
            s.push_str(&format!(
                "[[kernel]] void {name}(uint sg [[simdgroup_index_in_threadgroup]]) {{ }}\n"
            ));
        }
        s
    }

    #[test]
    fn the_prompt_kernels_bind_the_slot_map_and_the_row_is_rewritten() {
        let got = patch(&original(), false).unwrap();
        assert!(got.contains("const device int* FSR_MAP, constant uint* FSR_STRIDES)"));
        assert!(got.contains("FSR_MAP[expert]"));
        assert!(got.contains("WG += slot * FSR_STRIDES[0]"));
        assert!(got.contains("BU += slot * FSR_STRIDES[5]"));
        assert_eq!(got.matches("const device int* FSR_MAP [[buffer(27)]]").count(), 5);
        assert!(got.contains("[[max_total_threads_per_threadgroup(128)]] [[kernel]] void tf_gather_qmm6_nax_32("));
        // an already patched source refuses
        assert_eq!(patch(&got, false).err(), Some(FsrPromptPatch));
        // a moved marker refuses
        assert_eq!(patch("nothing", false).err(), Some(FsrPromptPatch));
    }
}
