//! Exact patches of the recorded expert kernels at 4 bits in groups of 32:
//! half-nibble codes and the balanced down.
//!
//! Port of `zig/src/families/flashnext/experts4.zig` (252 lines): every
//! function is a pure text patch over the recorded kernel sources. The
//! upstream walk over the grouped tile kernel is not ported: its source
//! (`kernel_sources.flashnext_gx`) is not in the port's kernel set.

use crate::variants::{Const, PatchError};

/// `down_rows<4, 32, 640>` with inputs 512.. (lanes 0-7) computed two rows a
/// lane and shuffled back to lanes 0-7 (experts4.zig:8 helper).
const HELPER: &str = r"// down_rows<4, 32, 640>, inputs 512.. on every lane and shuffled back: the same partials, order and sums
inline void down_rows_bal(const device uint32_t* W, const device bfloat* S, const device bfloat* B, size_t first,
                          const device bfloat* x, uint lane, thread float* out) {
  constexpr int RB = 320, KG = 20;
  const int m = int(lane & 7);
  float xv0[16], xv1[16], sum0 = 0.0f, sum1 = 0.0f;
  for (int i = 0; i < 16; i++) { xv0[i] = float(x[int(lane) * 16 + i]); sum0 += xv0[i]; }
  for (int i = 0; i < 16; i++) { xv1[i] = float(x[512 + m * 16 + i]); sum1 += xv1[i]; }
  float p1[2];
  for (int t = 0; t < 2; t++) {
    const int row = 2 * int(lane >> 3) + t;
    float q[16];
    lane_codes<4, 16>((const device uint8_t*)W + (first + row) * RB, 512 + m * 16, q);
    float d = 0.0f;
    for (int i = 0; i < 16; i++) d = fma(q[i], xv1[i], d);
    const size_t at = (first + row) * KG + (512 + m * 16) / 32;
    p1[t] = fma(float(S[at]), d, float(B[at]) * sum1);
  }
  for (int row = 0; row < 8; row++) {
    float q[16];
    lane_codes<4, 16>((const device uint8_t*)W + (first + row) * RB, int(lane) * 16, q);
    float d = 0.0f;
    for (int i = 0; i < 16; i++) d = fma(q[i], xv0[i], d);
    const size_t at = (first + row) * KG + int(lane) / 2;
    float acc = 0.0f;
    acc += fma(float(S[at]), d, float(B[at]) * sum0);
    const float q1 = simd_shuffle(p1[row & 1], ushort(8 * (row >> 1) + m));
    if (lane < 8) acc += q1;
    out[row] = acc;
  }
}
";

/// `lane_codes`' first loop lines: the half-nibble branch goes in before them
/// (experts4.zig:41).
const CODES_LOOP: &str = r"  for (int i = 0; i < VPT; i++) {
    const int bit = BITS * i, j = bit / 16, s = bit % 16;";

/// The half-nibble branch's own comment: a text that has it is patched
/// already (experts4.zig:44).
const HALF_MARK: &str = r"half nibbles: the same 16 values";

/// `lane_codes` at 4 bits as `fn_rows`' FZ_NIB 1 makes nibbles (experts4.zig:47).
const HALF_CODES: &str = r"  if (BITS == 4 && VPT == 16) { // half nibbles: the same 16 values
    for (int j = 0; j < 4; j += 2) {
      const uint w = uint(u[j]) | (uint(u[j + 1]) << 16);
      const half2 a = as_type<half2>(0x64006400u | (w & 0x000F000Fu)) - half2(1024.0h);
      const half2 b = as_type<half2>(0x64006400u | ((w >> 4) & 0x000F000Fu)) - half2(1024.0h);
      const half2 c = as_type<half2>(0x64006400u | ((w >> 8) & 0x000F000Fu)) - half2(1024.0h);
      const half2 d = as_type<half2>(0x64006400u | ((w >> 12) & 0x000F000Fu)) - half2(1024.0h);
      thread float* o = q + 4 * j;
      o[0] = float(a.x); o[1] = float(b.x); o[2] = float(c.x); o[3] = float(d.x);
      o[4] = float(a.y); o[5] = float(b.y); o[6] = float(c.y); o[7] = float(d.y);
    }
    return;
  }
";

/// The gate/up kernel's last parameter and its row line: a row count from
/// buffer 17 goes in after each (experts4.zig:86).
const GATE_PARAM: &str = r"  device float* WTS [[buffer(16)]],
";
const GATE_ROW: &str = r"  const int r = p / SLOTS, slot = p % SLOTS;
";
const GATE_MARK: &str = r"GROWS";

/// Each scale and bias read of the 4/32 expert kernels, and the same pair
/// through a 16-bit index (experts4.zig:103).
const INDEX_READS: [(&str, &str); 5] = [
    (
        r"ag[row] += fma(float(GSp[at]), dg, float(GBp[at]) * sum);",
        r"const uint gi = uint(((const device ushort*)GSp)[at]) * 2u; ag[row] += fma(float(GBp[gi]), dg, float(GBp[gi + 1]) * sum);",
    ),
    (
        r"au[row] += fma(float(USp[at]), du, float(UBp[at]) * sum);",
        r"const uint ui = uint(((const device ushort*)USp)[at]) * 2u; au[row] += fma(float(UBp[ui]), du, float(UBp[ui + 1]) * sum);",
    ),
    (
        r"acc += fma(float(S[at]), d, float(B[at]) * sums[c]);",
        r"{ const uint si = uint(((const device ushort*)S)[at]) * 2u; acc += fma(float(B[si]), d, float(B[si + 1]) * sums[c]); }",
    ),
    (
        r"p1[t] = fma(float(S[at]), d, float(B[at]) * sum1);",
        r"{ const uint si = uint(((const device ushort*)S)[at]) * 2u; p1[t] = fma(float(B[si]), d, float(B[si + 1]) * sum1); }",
    ),
    (
        r"acc += fma(float(S[at]), d, float(B[at]) * sum0);",
        r"{ const uint si = uint(((const device ushort*)S)[at]) * 2u; acc += fma(float(B[si]), d, float(B[si + 1]) * sum0); }",
    ),
];

/// The grouped tile kernel's reads (experts4.zig:121).
const TILE_READS: [(&str, &str); 2] = [
    (
        r"const device bfloat* db = (shared ? SDB : DB) + so;",
        r"const device bfloat* db = shared ? SDB : DB;",
    ),
    (
        r"const float sc = float(ds[c / 2]), bi = float(db[c / 2]);",
        r"const uint ti = uint(((const device ushort*)ds)[c / 2]) * 2u; const float sc = float(db[ti]), bi = float(db[ti + 1]);",
    ),
];

/// The down's two recorded calls (experts4.zig:143).
const CALLS: [(&str, &str); 2] = [
    (
        r"down_rows<SWB, SWG, NI>(SDW, SDS, SDB, size_t(d0), x, lane, out)",
        r"down_rows_bal(SDW, SDS, SDB, size_t(d0), x, lane, out)",
    ),
    (
        r"down_rows<WB, WG, NI>(DW, DS, DB, size_t(PICK[r * TOPK + k]) * D + d0, x, lane, out)",
        r"down_rows_bal(DW, DS, DB, size_t(PICK[r * TOPK + k]) * D + d0, x, lane, out)",
    ),
];

/// Every expert width in `consts` (WB, WG, SWB, SWG) is 4 bits in groups of
/// 32 (experts4.zig:66 q4).
pub fn q4(consts: &[Const<'_>]) -> bool {
    if consts.len() != 4 {
        return false;
    }
    for c in consts {
        let want: usize = if c.name.ends_with("WB") {
            4
        } else if c.name.ends_with("WG") {
            32
        } else {
            return false;
        };
        if c.value != want {
            return false;
        }
    }
    true
}

/// Whether `text` at `consts` is a recorded expert kernel whose
/// `lane_codes` can take half nibbles (experts4.zig:76 halfApplies).
pub fn half_applies(text: &str, consts: &[Const<'_>]) -> bool {
    q4(consts) && text.matches(CODES_LOOP).count() == 1 && !text.contains(HALF_MARK)
}

/// `text` with the half-nibble branch at the top of `lane_codes`' loop
/// (experts4.zig:81 half; `halfApplies` holds).
pub fn half(text: &str) -> String {
    text.replace(CODES_LOOP, &format!("{HALF_CODES}{CODES_LOOP}"))
}

/// Whether `text` at `consts` is the recorded 4/32 expert gate/up, not yet
/// taking a row count (experts4.zig:91 gateApplies).
pub fn gate_applies(text: &str, consts: &[Const<'_>]) -> bool {
    q4(consts)
        && text.matches(GATE_PARAM).count() == 1
        && text.matches(GATE_ROW).count() == 1
        && !text.contains(GATE_MARK)
}

/// `text` reading its row count from buffer 17 (experts4.zig:97 gated).
pub fn gated(text: &str) -> String {
    let p = text.replace(
        GATE_PARAM,
        &format!("{GATE_PARAM}  const constant int32_t* GROWS [[buffer(17)]],\n"),
    );
    p.replace(
        GATE_ROW,
        &format!("{GATE_ROW}  if (r >= GROWS[0]) return;\n"),
    )
}

/// `text` at 4/32 reading each scale and bias through the index and the table
/// (experts4.zig:112 indexed).
///
/// # Errors
/// [`PatchError::KernelPatch`] when not every width is 4/32, or a direct read
/// remains.
pub fn indexed(text: &str, consts: &[Const<'_>]) -> Result<String, PatchError> {
    if !q4(consts) {
        return Err(PatchError::KernelPatch);
    }
    let mut out = text.to_owned();
    for (from, to) in INDEX_READS {
        out = out.replace(from, to);
    }
    for direct in ["Sp[at])", "float(S[at])"] {
        if out.contains(direct) {
            return Err(PatchError::KernelPatch);
        }
    }
    Ok(out)
}

/// The grouped tile kernel reading each scale and bias through the index and
/// the table (experts4.zig:127 indexedGrouped).
///
/// # Errors
/// [`PatchError::KernelPatch`] when the tile reads are not exactly once each,
/// the index reads are not four, or a direct read remains.
pub fn indexed_grouped(text: &str) -> Result<String, PatchError> {
    let mut out = text.to_owned();
    let mut hits: usize = 0;
    for (from, to) in INDEX_READS {
        hits += out.matches(from).count();
        out = out.replace(from, to);
    }
    for (from, to) in TILE_READS {
        if out.matches(from).count() != 1 {
            return Err(PatchError::KernelPatch);
        }
        out = out.replace(from, to);
    }
    if hits != 4 {
        return Err(PatchError::KernelPatch);
    }
    for direct in ["Sp[at])", "float(S[at])", "float(db[c / 2])"] {
        if out.contains(direct) {
            return Err(PatchError::KernelPatch);
        }
    }
    Ok(out)
}

/// Whether `text` patched at `consts` is the recorded expert down with every
/// width 4/32 over 640 inputs (experts4.zig:149 applies).
pub fn applies(text: &str, consts: &[Const<'_>]) -> bool {
    if !q4(consts) {
        return false;
    }
    if text.matches("constexpr int NI = 640;").count() != 1 {
        return false;
    }
    for (from, _) in CALLS {
        if text.matches(from).count() != 1 {
            return false;
        }
    }
    text.matches("[[kernel]]").count() == 1
}

/// `text` with `down_rows_bal` before its kernel and both `down_rows` calls
/// taken by it (experts4.zig:157 balanced; `applies` holds).
pub fn balanced(text: &str) -> String {
    let mut out = text.replace("[[kernel]]", &format!("{HELPER}[[kernel]]"));
    for (from, to) in CALLS {
        out = out.replace(from, to);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::generated_sources;

    const AT4: [Const<'static>; 4] = [
        Const {
            name: "WB",
            value: 4,
        },
        Const {
            name: "WG",
            value: 32,
        },
        Const {
            name: "SWB",
            value: 4,
        },
        Const {
            name: "SWG",
            value: 32,
        },
    ];

    /// The recorded expert down takes the balanced rows only at 4/32
    /// everywhere (experts4.zig:163).
    #[test]
    fn the_recorded_expert_down_takes_the_balanced_rows_only_at_4_32() {
        let mut seen = 0;
        for recorded in generated_sources::SOURCES {
            if recorded.name.contains("qa_expert_gateup") {
                assert!(!applies(recorded.text, &AT4));
            }
            if !recorded.name.contains("qa_expert_down_y") {
                continue;
            }
            seen += 1;
            assert!(applies(recorded.text, &AT4));
            let out = balanced(recorded.text);
            for (from, _) in CALLS {
                assert_eq!(out.matches(from).count(), 0);
            }
            assert_eq!(out.matches("down_rows_bal(").count(), 3);
            let mut six = AT4;
            six[2].value = 6;
            assert!(!applies(recorded.text, &six));
            assert!(!applies(recorded.text, &AT4[0..2]));
        }
        assert_eq!(seen, 1);
    }

    /// Both recorded expert kernels take half nibbles at 4/32 only, once
    /// (experts4.zig:186).
    #[test]
    fn both_recorded_expert_kernels_take_half_nibbles_at_4_32_only_once() {
        let mut six = AT4;
        six[0].value = 6;
        let mut seen = 0;
        for recorded in generated_sources::SOURCES {
            if !recorded.name.contains("qa_expert_") {
                continue;
            }
            seen += 1;
            assert!(half_applies(recorded.text, &AT4));
            assert!(!half_applies(recorded.text, &six));
            let out = half(recorded.text);
            assert_eq!(out.matches(HALF_MARK).count(), 1);
            assert!(!half_applies(&out, &AT4)); // never twice
        }
        assert_eq!(seen, 2);
    }

    /// Both recorded expert kernels read every scale and bias through the
    /// index once patched (experts4.zig:206).
    #[test]
    fn both_recorded_expert_kernels_index_every_scale_and_bias() {
        let mut seen = 0;
        for recorded in generated_sources::SOURCES {
            if !recorded.name.contains("qa_expert_") {
                continue;
            }
            seen += 1;
            let full = if applies(recorded.text, &AT4) {
                balanced(recorded.text)
            } else {
                recorded.text.to_owned()
            };
            let out = indexed(&full, &AT4).unwrap();
            assert_eq!(out.matches("float(S[at])").count(), 0);
            assert!(out.matches("(const device ushort*)").count() >= 3);
            assert_eq!(indexed(&full, &AT4[0..2]), Err(PatchError::KernelPatch));
        }
        assert_eq!(seen, 2);
    }

    /// The recorded 4/32 expert gate/up takes a row count from buffer 17,
    /// once; the down is left alone (experts4.zig:225).
    #[test]
    fn the_recorded_expert_gateup_takes_a_row_count_once() {
        let mut seen = 0;
        for recorded in generated_sources::SOURCES {
            if recorded.name.contains("qa_expert_down_y") {
                assert!(!gate_applies(recorded.text, &AT4));
            }
            if !recorded.name.contains("qa_expert_gateup") {
                continue;
            }
            seen += 1;
            assert!(gate_applies(recorded.text, &AT4));
            let out = gated(recorded.text);
            assert_eq!(out.matches("[[buffer(17)]]").count(), 1);
            assert_eq!(out.matches("if (r >= GROWS[0]) return;").count(), 1);
            assert!(!gate_applies(&out, &AT4));
        }
        assert_eq!(seen, 1);
    }

    /// The grouped index reads on a synthetic text (upstream's walk over the
    /// grouped kernel is not ported: its source is absent).
    #[test]
    fn the_grouped_index_reads_are_patched_once() {
        let text = format!(
            "{}{}{}{}{}{}",
            INDEX_READS[0].0,
            INDEX_READS[0].0,
            INDEX_READS[1].0,
            INDEX_READS[2].0,
            TILE_READS[0].0,
            TILE_READS[1].0
        );
        let out = indexed_grouped(&text).unwrap();
        for direct in ["Sp[at])", "float(S[at])", "float(db[c / 2])"] {
            assert!(!out.contains(direct));
        }
        // a second pass has no tile reads left
        assert_eq!(indexed_grouped(&out), Err(PatchError::KernelPatch));
    }
}
