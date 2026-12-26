//! One FastH3 block in bf16: products on h3_gemm_32x64 (fp32 sums, MLX's K
//! order), routed attention in bf16.
//!
//! Port of `zig/src/families/h3/block.zig` (298 lines). The pure host launch
//! planning (kernel choice, swizzle band, parameter words and threadgroup
//! geometry) is ported; `run` and the Metal encoder/dispatch calls stay
//! documented GPU gaps.

use crate::geometry;
use crate::picture_prompt::HEAD_DIM;

/// Threadgroups walk 2^swizzle row tiles under each weight tile: 64 keep it
/// cached, where MLX's swizzle 2 walks 4
/// (upstream `block.zig:12  const swizzle`).
pub const SWIZZLE: usize = 6;

/// The fastest GEMM pipeline choice for `rows`
/// (upstream `block.zig:16  fn gemm`).
#[must_use]
pub fn gemm_is_whole(rows: usize) -> bool {
    rows % 64 == 0
}

/// The fused fc1+SwiGLU pipeline choice for `rows`
/// (upstream `block.zig:22  fn gemmSwiglu`).
#[must_use]
pub fn gemm_swiglu_is_whole(rows: usize) -> bool {
    rows % 64 == 0
}

/// Host launch planning for one block product
/// (upstream `block.zig:41  fn product`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Plan {
    pub whole: bool,
    pub band: usize,
    pub tn: usize,
    pub tm: usize,
    /// The 16-word shader argument block, unpacked as i32
    /// (upstream `block.zig:48-50`).
    pub values: [i32; 16],
    /// The dispatch groups (x, y, z) (upstream `block.zig:53`).
    pub groups: [usize; 3],
    /// The threadgroup size (x, y, z) (upstream `block.zig:53`).
    pub threads: [usize; 3],
}

fn i32_values(values: &[usize]) -> Result<[i32; 16], geometry::Error> {
    let mut p = [0i32; 16];
    for (i, &v) in values.iter().enumerate() {
        p[i] = i32::try_from(v).map_err(|_| geometry::Error::H3BufferSizeOverflow)?;
    }
    Ok(p)
}

/// `product`'s host plan for a GEMM
/// (upstream `block.zig:41  fn product`, `block.zig:15  fn gemm`).
///
/// # Errors
/// [`geometry::Error::H3BufferSizeOverflow`] for a shader word past i32.
pub fn gemm_plan(rows: usize, n: usize, k: usize) -> Result<Plan, geometry::Error> {
    product_plan(rows, n, k, SWIZZLE, 128)
}

/// `product`'s host plan at an explicit swizzle and thread count.
///
/// # Errors
/// [`geometry::Error::H3BufferSizeOverflow`].
pub fn product_plan(
    rows: usize,
    n: usize,
    k: usize,
    s: usize,
    threads: usize,
) -> Result<Plan, geometry::Error> {
    let band = 1usize << s;
    let tn = n / 128;
    let tm = rows.div_ceil(64);
    let values = i32_values(&[rows, n, k, k, k, n, tn, tm, s, k / 256])?;
    Ok(Plan {
        whole: gemm_is_whole(rows),
        band,
        tn,
        tm,
        values,
        groups: [tn * band, tm.div_ceil(band), 1],
        threads: [32, 4, threads / 128],
    })
}

/// `productSwiglu`'s host plan
/// (upstream `block.zig:26  fn productSwiglu`, `block.zig:21  fn gemmSwiglu`).
///
/// # Errors
/// [`geometry::Error::H3BufferSizeOverflow`] for a shader word past i32.
pub fn gemm_swiglu_plan(
    rows: usize,
    mlp: usize,
    k: usize,
    gate_first: bool,
) -> Result<Plan, geometry::Error> {
    product_swiglu_plan(rows, mlp, k, SWIZZLE, gate_first)
}

/// `productSwiglu`'s host plan at an explicit swizzle.
///
/// # Errors
/// [`geometry::Error::H3BufferSizeOverflow`].
pub fn product_swiglu_plan(
    rows: usize,
    mlp: usize,
    k: usize,
    s: usize,
    gate_first: bool,
) -> Result<Plan, geometry::Error> {
    let band = 1usize << s;
    let tn = mlp / 64;
    let tm = rows.div_ceil(64);
    let values = i32_values(&[
        rows,
        mlp,
        k,
        k,
        k,
        mlp,
        tn,
        tm,
        s,
        k / 256,
        usize::from(gate_first),
    ])?;
    Ok(Plan {
        whole: gemm_swiglu_is_whole(rows),
        band,
        tn,
        tm,
        values,
        groups: [tn * band, tm.div_ceil(band), 1],
        threads: [32, 4, 1],
    })
}

/// Host launch planning for one modulated norm
/// (upstream `block.zig:57  fn norm`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NormPlan {
    pub values: [i32; 6],
    pub eps: f32,
    pub groups: [usize; 3],
    pub threads: [usize; 3],
}

/// The norm's six shader words, its epsilon and one block a row
/// (upstream `block.zig:66-69`).
///
/// # Errors
/// [`geometry::Error::H3BufferSizeOverflow`] for a shader word past i32.
pub fn norm_plan(
    rows: usize,
    hidden: usize,
    lines: usize,
    gate: Option<i32>,
    scale: i32,
    shift: i32,
) -> Result<NormPlan, geometry::Error> {
    let base = i32_values(&[rows, hidden, lines])?;
    let values = [
        base[0],
        base[1],
        base[2],
        gate.unwrap_or(-1),
        scale,
        shift,
    ];
    Ok(NormPlan {
        values,
        eps: 1e-5,
        groups: [rows, 1, 1],
        threads: [32, 1, 1],
    })
}

/// Host launch planning for one attention call
/// (upstream `block.zig:72  fn attend`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AttendPlan {
    pub values: [i32; 4],
    pub scale: f32,
    pub groups: [usize; 3],
    pub threads: [usize; 3],
}

/// The attention's four shader words, head scale and dispatch geometry
/// (upstream `block.zig:80-83`).
///
/// # Errors
/// [`geometry::Error::H3BufferSizeOverflow`] for a shader word past i32.
pub fn attend_plan(
    heads: usize,
    queries: usize,
    keys: usize,
    first: usize,
    per_query: bool,
) -> Result<AttendPlan, geometry::Error> {
    let packed = i32_values(&[queries, keys, first, usize::from(per_query)])?;
    let values = [packed[0], packed[1], packed[2], packed[3]];
    Ok(AttendPlan {
        values,
        scale: 1.0 / (HEAD_DIM as f32).sqrt(),
        groups: [queries, heads, 1],
        threads: [256, 1, 1],
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Port-added: the GEMM plan matches MLX's 32x32 band of 4 geometry
    /// folded into the 32x64 warp product, across band edges and ragged
    /// rows.
    #[test]
    fn the_gemm_plan_keeps_the_swizzle_band_across_edges_and_ragged_rows() {
        assert_eq!(SWIZZLE, 6);
        let p = gemm_plan(1024, 256, 512).unwrap();
        assert!(p.whole);
        assert_eq!(p.tn, 2);
        assert_eq!(p.tm, 16);
        assert_eq!(p.band, 64);
        assert_eq!(p.groups, [128, 1, 1]);
        assert_eq!(p.threads, [32, 4, 1]);
        assert_eq!(
            p.values[..10],
            [1024, 256, 512, 512, 512, 256, 2, 16, 6, 2]
        );
        assert_eq!(&p.values[10..], &[0; 6]);

        // a band edge and a ragged tile
        let ragged = gemm_plan(64 * 65 + 24, 256, 512).unwrap();
        assert!(!ragged.whole);
        assert_eq!(ragged.tm, 66);
        assert_eq!(ragged.groups, [128, 2, 1]);
    }

    /// Port-added: the fused fc1+SwiGLU plan keeps both gate layouts and the
    /// one-row-block threadgroup.
    #[test]
    fn the_swiglu_plan_keeps_both_gate_layouts_and_the_single_warp_block() {
        for gate_first in [false, true] {
            let p = gemm_swiglu_plan(64 * 65, 256, 512, gate_first).unwrap();
            assert!(p.whole);
            assert_eq!(p.tn, 4);
            assert_eq!(p.tm, 65);
            assert_eq!(p.groups, [4 * 64, 2, 1]);
            assert_eq!(p.threads, [32, 4, 1]);
            assert_eq!(
                p.values[..11],
                [
                    64 * 65,
                    256,
                    512,
                    512,
                    512,
                    256,
                    4,
                    65,
                    6,
                    2,
                    i32::from(gate_first)
                ]
            );
        }
    }

    /// Port-added: norm and attention pack the exact shader words and
    /// dispatch sizes.
    #[test]
    fn norm_and_attention_plans_pack_the_shader_words() {
        let n = norm_plan(128, 5376, 3, Some(5), 1, 0).unwrap();
        assert_eq!(n.values, [128, 5376, 3, 5, 1, 0]);
        assert_eq!(n.eps, 1e-5);
        assert_eq!(n.groups, [128, 1, 1]);
        assert_eq!(n.threads, [32, 1, 1]);
        let no_gates = norm_plan(1, 2, 3, None, 1, 3).unwrap();
        assert_eq!(no_gates.values[3], -1);

        let a = attend_plan(64, 128, 128, 0, false).unwrap();
        assert_eq!(a.values, [128, 128, 0, 0]);
        assert!((a.scale - 1.0 / 128f32.sqrt()).abs() < f32::EPSILON);
        assert_eq!(a.groups, [128, 64, 1]);
        assert_eq!(a.threads, [256, 1, 1]);
    }
}
