//! What one rank keeps of a layer under the head split: stitched
//! in-projection rows, conv channels and per-head values.
//!
//! Port of `zig/src/families/flashnext/heads_cut.zig` (102 lines): `Stitch`,
//! `convChannels` (`:33`), `valueHeads` (`:42`), `delta` (`:48`), `attention`
//! (`:61`), `convRows` (`:86`) and `valueSlice` (`:98`).
//!
//! Reuses the existing head geometry (`cuda_heads::Heads`), the split cut
//! (`cuda_modelopt_experts::Cut`), the ranged rows (`cuda_projection_load::
//! Ranges`, `copy_ranges`), and `tensorfold_cuda::qmmf::split_k`
//! (`qmmf.zig:42  splitK`). Labelled adaptation: the allocator argument is
//! dropped in favour of an owned `Vec<u8>`; `convRows` borrows the immutable
//! `Tensor` slice the way the shared Rust safetensors reader exposes it.

use tensorfold_cuda::qmmf;
use tensorfold_safetensors::{DType, Tensor};

use crate::cuda_heads::Heads;
use crate::cuda_modelopt_experts::Cut;
use crate::cuda_projection_load::{Ranges, copy_ranges};
use crate::cuda_prompt_wt::{DIMS, GDN_DK, GDN_DV, GDN_TAPS, HEAD_DIM, INDEX_DIM, INDEX_HEADS};

/// Upstream: `heads_cut.zig:11  pub const delta_parts`.
pub const DELTA_PARTS: [&str; 4] = [".in_proj_qkv", ".in_proj_z", ".in_proj_b", ".in_proj_a"];
/// Upstream: `heads_cut.zig:12  pub const attention_parts`.
pub const ATTENTION_PARTS: [&str; 4] = [".q_proj", ".k_proj", ".v_proj", ".indexer.index_qk_proj"];

/// The module's refusals (upstream's inline error names).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    UnevenHeadSplit,
    UnexpectedTensor,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::UnevenHeadSplit => "UnevenHeadSplit",
            Error::UnexpectedTensor => "UnexpectedTensor",
        })
    }
}

impl std::error::Error for Error {}

/// One rank's cut of a stitched in-projection: each part's kept rows, the
/// local width, the whole shape's K slices (upstream `heads_cut.zig:15 Stitch`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Stitch {
    pub ranges: [Ranges; 4],
    pub n: usize,
    pub sk: u32,
}

/// `h` divides every count of the full heads by one world, and `rank` is one
/// of its ranks (`heads_cut.zig:18 check`).
fn check(h: Heads, rank: usize) -> Result<(), Error> {
    let f = Heads::FULL;
    if h.nk == 0 || f.nk % h.nk != 0 {
        return Err(Error::UnevenHeadSplit);
    }
    let w = (f.nk / h.nk) as usize;
    if f.nv as usize != w * h.nv as usize
        || f.q as usize != w * h.q as usize
        || f.kv as usize != w * h.kv as usize
        || rank >= w
    {
        return Err(Error::UnevenHeadSplit);
    }
    Ok(())
}

fn span(from: usize, width: usize) -> Cut {
    Cut {
        from,
        to: from + width,
    }
}

/// The q, k and v channels of the rank's key and value heads, in the layout
/// `in_proj_qkv` and conv1d share.
///
/// Upstream: `heads_cut.zig:33  pub fn convChannels`.
///
/// # Errors
/// [`Error::UnevenHeadSplit`] for a heads count or rank the split does not divide.
pub fn conv_channels(h: Heads, rank: usize) -> Result<Ranges, Error> {
    check(h, rank)?;
    let qk = h.nk as usize * GDN_DK;
    let v = h.nv as usize * GDN_DV;
    let whole_qk = Heads::FULL.nk as usize * GDN_DK;
    Ok(Ranges::of(&[
        span(rank * qk, qk),
        span(whole_qk + rank * qk, qk),
        span(2 * whole_qk + rank * v, v),
    ]))
}

/// The rank's value heads, the rows of `in_proj_b` and `in_proj_a` and the
/// entries of `A_log` and `dt_bias`.
///
/// Upstream: `heads_cut.zig:42  pub fn valueHeads`.
///
/// # Errors
/// [`Error::UnevenHeadSplit`] for a heads count or rank the split does not divide.
pub fn value_heads(h: Heads, rank: usize) -> Result<Cut, Error> {
    check(h, rank)?;
    Ok(span(rank * h.nv as usize, h.nv as usize))
}

/// The DeltaNet in-projection: q, k and v channels, z of each value head, then
/// b and a.
///
/// Upstream: `heads_cut.zig:48  pub fn delta`.
///
/// # Errors
/// [`Error::UnevenHeadSplit`] for a heads count or rank the split does not divide.
pub fn delta(h: Heads, rank: usize) -> Result<Stitch, Error> {
    let vh = value_heads(h, rank)?;
    let z = h.nv as usize * GDN_DV;
    let s = Stitch {
        ranges: [
            conv_channels(h, rank)?,
            Ranges::of(&[span(rank * z, z)]),
            Ranges::of(&[vh]),
            Ranges::of(&[vh]),
        ],
        n: h.proj_width(),
        sk: qmmf::split_k(Heads::FULL.proj_width(), DIMS),
    };
    debug_assert_eq!(rows(s.ranges), s.n);
    Ok(s)
}

/// The attention in-projection: each query head's q and gate rows, k and v of
/// the KV head, the indexer whole.
///
/// Upstream: `heads_cut.zig:61  pub fn attention`.
///
/// # Errors
/// [`Error::UnevenHeadSplit`] for a heads count or rank the split does not divide.
pub fn attention(h: Heads, rank: usize) -> Result<Stitch, Error> {
    check(h, rank)?;
    let q = h.q as usize * 2 * HEAD_DIM;
    let kv = h.kv as usize * HEAD_DIM;
    let s = Stitch {
        ranges: [
            Ranges::of(&[span(rank * q, q)]),
            Ranges::of(&[span(rank * kv, kv)]),
            Ranges::of(&[span(rank * kv, kv)]),
            Ranges::of(&[span(0, INDEX_HEADS * INDEX_DIM + INDEX_DIM)]),
        ],
        n: h.proj_n(),
        sk: qmmf::split_k(Heads::FULL.proj_n(), DIMS),
    };
    debug_assert_eq!(rows(s.ranges), s.n);
    Ok(s)
}

fn rows(ranges: [Ranges; 4]) -> usize {
    ranges.iter().map(Ranges::rows).sum()
}

/// The rank's channels of a BF16 conv1d weight (channel-major, `taps` per
/// channel), copied before the store moves on.
///
/// Upstream: `heads_cut.zig:86  pub fn convRows`.
///
/// # Errors
/// [`Error::UnevenHeadSplit`] for a heads count or rank the split does not
/// divide; [`Error::UnexpectedTensor`] for a non-BF16, empty, wrong-row or
/// short tensor.
pub fn conv_rows(t: &Tensor<'_>, h: Heads, rank: usize) -> Result<Vec<u8>, Error> {
    let kept = conv_channels(h, rank)?;
    let row = GDN_TAPS * 2;
    if t.dtype != DType::BF16
        || t.rank() == 0
        || t.dim(0) != Heads::FULL.conv_dim()
        || t.data.len() != t.dim(0) * row
    {
        return Err(Error::UnexpectedTensor);
    }
    let mut out = vec![0u8; h.conv_dim() * row];
    let wrote = copy_ranges(&mut out, t.data, row, kept).map_err(|_| Error::UnexpectedTensor)?;
    if wrote != out.len() {
        return Err(Error::UnexpectedTensor);
    }
    Ok(out)
}

/// The rank's entries of a per-value-head vector (`A_log`, `dt_bias`) of the
/// full heads.
///
/// Upstream: `heads_cut.zig:98  pub fn valueSlice`.
///
/// # Errors
/// [`Error::UnexpectedTensor`] when `values` is not the full head count;
/// [`Error::UnevenHeadSplit`] for a heads count or rank the split does not divide.
pub fn value_slice(values: &[f32], h: Heads, rank: usize) -> Result<&[f32], Error> {
    if values.len() != Heads::FULL.nv as usize {
        return Err(Error::UnexpectedTensor);
    }
    let c = value_heads(h, rank)?;
    Ok(&values[c.from..c.to])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn expect_ranges(want: &[(usize, usize)], got: Ranges) {
        assert_eq!(want.len(), got.len);
        for (&(from, to), c) in want.iter().zip(got.items()) {
            assert_eq!((c.from, c.to), (from, to));
        }
    }

    // Port-added: upstream carries no inline tests for heads_cut; the ranges
    // and K-slice pinning are otherwise exercised from cuda_projection_load_test.
    #[test]
    fn port_added_delta_and_attention_ranges_rows_and_slice_counts_match_the_design() {
        for r in 0..2 {
            let d = delta(Heads::HALF, r).unwrap();
            let qkv = [
                (1024 * r, 1024 * r + 1024),
                (2048 + 1024 * r, 3072 + 1024 * r),
                (4096 + 3072 * r, 7168 + 3072 * r),
            ];
            expect_ranges(&qkv, d.ranges[0]);
            expect_ranges(&[(3072 * r, 3072 * r + 3072)], d.ranges[1]);
            for kept in &d.ranges[2..] {
                expect_ranges(&[(24 * r, 24 * r + 24)], *kept);
            }
            assert_eq!(d.n, 8240);
            assert_eq!(rows(d.ranges), d.n);
            assert_eq!(d.sk, qmmf::split_k(16_480, DIMS));
            expect_ranges(&qkv, conv_channels(Heads::HALF, r).unwrap());
            assert_eq!(
                value_heads(Heads::HALF, r).unwrap(),
                Cut {
                    from: 24 * r,
                    to: 24 * r + 24
                }
            );

            let a = attention(Heads::HALF, r).unwrap();
            expect_ranges(&[(6144 * r, 6144 * r + 6144)], a.ranges[0]);
            for kept in &a.ranges[1..3] {
                expect_ranges(&[(256 * r, 256 * r + 256)], *kept);
            }
            expect_ranges(&[(0, 640)], a.ranges[3]);
            assert_eq!(a.n, 7296);
            assert_eq!(rows(a.ranges), a.n);
            assert_eq!(a.sk, qmmf::split_k(13_952, DIMS));
        }
        let whole = delta(Heads::FULL, 0).unwrap();
        assert_eq!(whole.n, 16_480);
        expect_ranges(&[(0, 6144)], whole.ranges[1]);
        assert_eq!(attention(Heads::FULL, 0).unwrap().n, 13_952);
        assert_eq!(delta(Heads::FULL, 1).unwrap_err(), Error::UnevenHeadSplit);
        assert_eq!(
            attention(Heads::HALF, 2).unwrap_err(),
            Error::UnevenHeadSplit
        );
        assert_eq!(
            delta(
                Heads {
                    nk: 8,
                    nv: 24,
                    q: 24,
                    kv: 2
                },
                0
            )
            .unwrap_err(),
            Error::UnevenHeadSplit
        );
        assert_eq!(
            value_heads(
                Heads {
                    nk: 0,
                    nv: 24,
                    q: 12,
                    kv: 1
                },
                0
            )
            .unwrap_err(),
            Error::UnevenHeadSplit
        );
        assert_eq!(
            value_heads(
                Heads {
                    nk: 8,
                    nv: 0x8000_0018,
                    q: 12,
                    kv: 1
                },
                0
            )
            .unwrap_err(),
            Error::UnevenHeadSplit
        );
    }

    #[test]
    fn port_added_conv_rows_and_value_slice_keep_each_ranks_channels_and_heads() {
        let mut whole = vec![0u8; 10_240 * GDN_TAPS * 2];
        for i in 0..10_240 * GDN_TAPS {
            let x = ((i.wrapping_add(9 * 0x100_0003)).wrapping_mul(0x9E37_79B1)) as u32;
            let v = (x >> 16) as u16;
            whole[i * 2..][..2].copy_from_slice(&v.to_le_bytes());
        }
        let t = Tensor {
            dtype: DType::BF16,
            shape: &[10_240, 1, 4, 1, 1],
            data: &whole,
        };
        let values: Vec<f32> = (0..48).map(|i| i as f32).collect();
        for r in 0..2 {
            let local = conv_rows(&t, Heads::HALF, r).unwrap();
            assert_eq!(local.len(), 5120 * GDN_TAPS * 2);
            for row in 0..5120 {
                let channel = if row < 1024 {
                    1024 * r + row
                } else if row < 2048 {
                    2048 + 1024 * r + row - 1024
                } else {
                    4096 + 3072 * r + row - 2048
                };
                assert_eq!(&whole[channel * 8..][..8], &local[row * 8..][..8]);
            }
            let kept = value_slice(&values, Heads::HALF, r).unwrap();
            assert_eq!(kept.len(), 24);
            for (i, &v) in kept.iter().enumerate() {
                assert_eq!(v, (24 * r + i) as f32);
            }
        }
        let short = Tensor {
            dtype: DType::BF16,
            shape: t.shape,
            data: &whole[..whole.len() - 2],
        };
        assert_eq!(
            conv_rows(&short, Heads::HALF, 0).unwrap_err(),
            Error::UnexpectedTensor
        );
        let other = Tensor {
            dtype: DType::F32,
            shape: t.shape,
            data: &whole,
        };
        assert_eq!(
            conv_rows(&other, Heads::HALF, 0).unwrap_err(),
            Error::UnexpectedTensor
        );
        assert_eq!(
            value_slice(&values[..24], Heads::HALF, 0).unwrap_err(),
            Error::UnexpectedTensor
        );
        assert_eq!(
            value_slice(&values, Heads::HALF, 2).unwrap_err(),
            Error::UnevenHeadSplit
        );
    }
}
