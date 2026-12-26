//! Host-testable slice of `zig/src/cli/cuda_kernel_checks.zig` (158 lines):
//! the projection list, deterministic bf16 input/group-sum math, capability
//! gate and the report lines. The live `check` loop drives a Nemotron CUDA
//! engine (`e.ops()` uploads/downloads and kernel launches), which stays with
//! the CUDA host; the pure rules below are exactly what it decides.

use std::fmt::Write as _;

/// Projection widths the check walks: every width from 1 to 16 rows.
///
/// Upstream: `cuda_kernel_checks.zig:83 check` and `:106 check` (`for (1..17)`).
pub const MAX_WIDTH: usize = 16;

/// qmm_group's cluster sum over K slices needs sm_90.
///
/// Upstream: `cuda_kernel_checks.zig:37 check`.
#[must_use]
pub fn clusters(capability: u32) -> bool {
    capability >= 90
}

/// The clause naming what a lane format's widths are compared against.
///
/// Upstream: `cuda_kernel_checks.zig:137 check`.
#[must_use]
pub fn against(clusters: bool) -> &'static str {
    if clusters {
        "its 16-row bytes and qmm_group"
    } else {
        "its 16-row bytes, and qmm_group where K is one slice (no clusters before sm_90)"
    }
}

/// A checkpoint block kind as the projection walk reads it.
///
/// Upstream: `cuda_kernel_checks.zig:46 check` (`.mamba`, `.attention`, `.moe`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlockKind {
    Mamba,
    Attention,
    Moe,
}

/// The named projections checked, in upstream's order: each block's matrices,
/// then head, MTP projections and draft head.
///
/// Upstream: `cuda_kernel_checks.zig:43 check` (`Named` and the append walk).
#[must_use]
pub fn projection_names(blocks: &[BlockKind], has_mtp: bool, has_draft_head: bool) -> Vec<&'static str> {
    let mut named = Vec::new();
    for blk in blocks {
        match blk {
            BlockKind::Mamba => {
                named.push("in_proj");
                named.push("out_proj");
            }
            BlockKind::Attention => {
                named.push("qkv");
                named.push("o");
            }
            BlockKind::Moe => {}
        }
    }
    named.push("head");
    if has_mtp {
        named.push("mtp eh_proj");
        named.push("mtp qkv");
        named.push("mtp o");
    }
    if has_draft_head {
        named.push("draft head");
    }
    named
}

/// Why [`inputs_from_f32`] refused its shape.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InputError {
    Shape,
}

impl std::fmt::Display for InputError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Shape")
    }
}

impl std::error::Error for InputError {}

/// The activation matrix and its 64-group fp32 sums.
///
/// Upstream: `cuda_kernel_checks.zig:8 inputs`'s returned struct.
#[derive(Clone, Debug, PartialEq)]
pub struct Inputs {
    pub x: Vec<u16>,
    pub xs: Vec<f32>,
}

/// One f32 truncated to the high bf16 half.
///
/// Upstream: `cuda_kernel_checks.zig:14 inputs` (`@truncate(@as(u32, @bitCast(f)) >> 16)`).
#[must_use]
pub fn bf16_truncate(f: f32) -> u16 {
    (f.to_bits() >> 16) as u16
}

/// Builds deterministic bf16 activations and their fp32 64-group sums from
/// caller-provided f32 draws.
///
/// Upstream: `cuda_kernel_checks.zig:8 inputs` (RNG draws replaced by the
/// `values` slice for host testing).
///
/// # Errors
/// [`InputError::Shape`] when `rows` or `k` is zero, `k` is not a multiple of
/// 64, or `values.len() != rows * k`.
pub fn inputs_from_f32(values: &[f32], rows: usize, k: usize) -> Result<Inputs, InputError> {
    if rows == 0 || k == 0 || k % 64 != 0 || values.len() != rows * k {
        return Err(InputError::Shape);
    }
    let x: Vec<u16> = values.iter().map(|v| bf16_truncate(*v)).collect();
    let mut xs = Vec::with_capacity(rows * (k / 64));
    for r in 0..rows {
        for g in 0..k / 64 {
            let mut s = 0.0f32;
            for v in &x[r * k + g * 64..][..64] {
                s += f32::from_bits(u32::from(*v) << 16);
            }
            xs.push(s);
        }
    }
    Ok(Inputs { x, xs })
}

/// The `PASS`/`FAIL` word both summary lines lead with.
#[must_use]
fn verdict(bad: usize) -> &'static str {
    if bad == 0 {
        "PASS"
    } else {
        "FAIL"
    }
}

/// The lane_gemv summary line.
///
/// Upstream: `cuda_kernel_checks.zig:138 check`.
#[must_use]
pub fn summary_line(bad: usize, cases: usize, splits: usize, clusters: bool) -> String {
    format!(
        "{} lane_gemv: {} of {} projection cases byte-equal to {}; {} split-K cases among them\n",
        verdict(bad),
        cases.saturating_sub(bad),
        cases,
        against(clusters),
        splits
    )
}

/// A lane-format projection's `DIFFER` line.
///
/// Upstream: `cuda_kernel_checks.zig:90 check`.
#[must_use]
pub fn differ_lane_line(name: &str, n: usize, k: usize, tag: &str, rows: usize) -> String {
    format!("DIFFER {name} ({n}x{k}, {tag}) at {rows} rows\n")
}

/// An affine4 projection's `DIFFER` line.
///
/// Upstream: `cuda_kernel_checks.zig:130 check`.
#[must_use]
pub fn differ_affine_line(name: &str, n: usize, k: usize, sk: usize, rows: usize) -> String {
    format!("DIFFER {name} ({n}x{k}, {sk} K slices) at {rows} rows\n")
}

/// The forked-MoE summary line.
///
/// Upstream: `cuda_kernel_checks.zig:157 forkedMoe`.
#[must_use]
pub fn forked_moe_line(bad: usize, cases: usize) -> String {
    format!(
        "{} forked MoE: {} of {} (layer, rows) cases byte-equal to the one-stream MoE\n",
        verdict(bad),
        cases.saturating_sub(bad),
        cases
    )
}

/// The check's exit code: 0 only when both the projections and forked MoE match.
///
/// Upstream: `cuda_kernel_checks.zig:141 check`.
#[must_use]
pub fn exit_code(bad: usize, mbad: usize) -> u8 {
    if bad == 0 && mbad == 0 { 0 } else { 1 }
}

/// Renders a list of lines with [`std::fmt::Write`].
#[must_use]
pub fn join_report(lines: &[String]) -> String {
    let mut out = String::new();
    for line in lines {
        let _ = out.write_str(line);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Port-added: the sm_90 cluster gate and exact `against` wording
    /// (upstream `cuda_kernel_checks.zig:37`, `:137`).
    #[test]
    fn cluster_gate_is_sm90_and_against_names_the_rule() {
        assert!(!clusters(89));
        assert!(clusters(90));
        assert!(clusters(100));
        assert_eq!(
            against(true),
            "its 16-row bytes and qmm_group"
        );
        assert_eq!(
            against(false),
            "its 16-row bytes, and qmm_group where K is one slice (no clusters before sm_90)"
        );
    }

    /// Port-added: the named projections follow upstream's block walk and MTP /
    /// draft-head append order (upstream `cuda_kernel_checks.zig:43-63`).
    #[test]
    fn projection_names_follow_block_order_and_optional_heads() {
        use BlockKind::{Attention, Mamba, Moe};
        assert_eq!(
            projection_names(&[Mamba, Attention, Moe], false, false),
            vec!["in_proj", "out_proj", "qkv", "o", "head"]
        );
        assert_eq!(
            projection_names(&[Moe], true, true),
            vec![
                "head",
                "mtp eh_proj",
                "mtp qkv",
                "mtp o",
                "draft head"
            ]
        );
        assert_eq!(projection_names(&[], false, false), vec!["head"]);
    }

    /// Port-added: bf16 truncation takes the high half and group sums widen
    /// each bf16 back to f32 in 64-value groups (upstream
    /// `cuda_kernel_checks.zig:12-20`).
    #[test]
    fn inputs_truncate_to_bf16_and_sum_64_value_groups() {
        assert_eq!(bf16_truncate(1.0), 0x3f80);
        assert_eq!(bf16_truncate(-1.0), 0xbf80);
        assert_eq!(bf16_truncate(3.0), 0x4040);
        assert_eq!(bf16_truncate(-0.25), 0xbe80);
        assert_eq!(inputs_from_f32(&[1.0], 1, 64), Err(InputError::Shape));
        let mut values = vec![1.0f32; 128];
        let inputs = inputs_from_f32(&values, 1, 128).unwrap();
        assert_eq!(inputs.x.len(), 128);
        assert_eq!(inputs.xs, vec![64.0, 64.0]);
        // A second row with mixed magnitudes sums each group independently.
        values.extend_from_slice(&[1.0; 64]);
        values.extend_from_slice(&[-0.25; 64]);
        let inputs = inputs_from_f32(&values, 2, 128).unwrap();
        assert_eq!(inputs.xs, vec![64.0, 64.0, 64.0, -16.0]);
        assert_eq!(inputs.x[128], 0x3f80);
        assert_eq!(inputs.x[192], 0xbe80);
        assert_eq!(inputs_from_f32(&[1.0; 65], 1, 65), Err(InputError::Shape));
    }

    /// Port-added: summary/DIFFER/forked lines and exit code match upstream's
    /// exact formatting (upstream `cuda_kernel_checks.zig:90`, `:130`, `:138`,
    /// `:141`, `:157`).
    #[test]
    fn report_lines_and_exit_code_match_upstream() {
        let line = summary_line(2, 10, 4, true);
        assert_eq!(
            line,
            "FAIL lane_gemv: 8 of 10 projection cases byte-equal to its 16-row bytes and qmm_group; 4 split-K cases among them\n"
        );
        assert!(summary_line(0, 10, 0, false).starts_with("PASS lane_gemv: 10 of 10"));
        assert_eq!(
            differ_lane_line("qkv", 256, 512, "q4", 7),
            "DIFFER qkv (256x512, q4) at 7 rows\n"
        );
        assert_eq!(
            differ_affine_line("in_proj", 4096, 1024, 4, 16),
            "DIFFER in_proj (4096x1024, 4 K slices) at 16 rows\n"
        );
        assert_eq!(
            forked_moe_line(0, 32),
            "PASS forked MoE: 32 of 32 (layer, rows) cases byte-equal to the one-stream MoE\n"
        );
        assert!(forked_moe_line(1, 32).starts_with("FAIL forked MoE: 31 of 32"));
        assert_eq!(exit_code(0, 0), 0);
        assert_eq!(exit_code(1, 0), 1);
        assert_eq!(exit_code(0, 1), 1);
        assert_eq!(join_report(&[differ_lane_line("a", 1, 64, "q4", 1), forked_moe_line(0, 1)]),
            "DIFFER a (1x64, q4) at 1 rows\nPASS forked MoE: 1 of 1 (layer, rows) cases byte-equal to the one-stream MoE\n");
        assert_eq!(MAX_WIDTH, 16);
    }
}
