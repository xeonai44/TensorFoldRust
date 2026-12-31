//! Host metadata and 2-D copy plans for the padded prefill heads glue:
//! sixteen or twenty-four real heads lead the unchanged 32-head prefill
//! core's, the rest zero, in group-major layout.
//!
//! Host subset of `zig/src/families/deepseek_v41/prefill_heads.zig`
//! (`core_heads`, `padded`, `part`, and the argument checks/geometry of
//! `glue`; the three host walks of `prefill_heads_copy_test.zig`). The
//! emitter helpers `query`/`sink`/`extract` need the unported block
//! emitter and the CUDA `cuMemsetD8Async`/`cuMemcpy2DAsync_v2` device
//! execution in `glue` stays a device gap; `gluePlan` produces the same
//! zero and copy geometry, and `applyHost` is the byte-equivalent host
//! simulation used by the walks.

use crate::block_calls::{Dt, Tensor};

/// The core's head count: a padded rank runs these, its own heads first.
///
/// Upstream: `prefill_heads.zig:9  pub const core_heads`.
pub const CORE_HEADS: i64 = 32;

/// A glue call's refusal (`prefill_heads.zig:38  error.BadGlue`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadGlue,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("BadGlue")
    }
}

impl std::error::Error for Error {}

/// A rank whose heads go through the padded core: four ranks (16 heads)
/// and three ranks' 24-head shares
/// (`prefill_heads.zig:12  pub fn padded`).
#[must_use]
pub fn padded(heads: i64) -> bool {
    heads == 16 || heads == 24
}

/// `real` of `full` as a whole ratio the copies accept: a half (16 of 32)
/// or three quarters (24 of 32) (`prefill_heads.zig:17  fn part`).
#[must_use]
pub fn part(real: i64, full: i64) -> bool {
    real > 0 && (2 * real == full || 4 * real == 3 * full)
}

/// A glue copy's geometry, mirroring `cuda.abi.Memcpy2D` plus the
/// optional whole-destination zeroing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GluePlan {
    /// Bytes zeroed at the destination's offset (`cuMemsetD8Async`),
    /// zero when the copy alone writes.
    pub zero_bytes: usize,
    /// Copy source offset from the tensor's base, in bytes.
    pub src_offset: i64,
    /// Copy destination offset from the tensor's base, in bytes.
    pub dst_offset: i64,
    pub src_pitch: usize,
    pub dst_pitch: usize,
    pub width: usize,
    pub height: usize,
}

/// Validates the head-copy call and returns its copy plan, or `None`
/// when `name` is not a `glue.pf_heads_` call
/// (`prefill_heads.zig:38  pub fn glue`).
///
/// # Errors
/// [`Error::BadGlue`] for a malformed argument pair or unsupported head
/// ratio/count.
pub fn glue_plan(
    name: &str,
    src: &Tensor<'_>,
    dst: &Tensor<'_>,
) -> Result<Option<GluePlan>, Error> {
    if !name.starts_with("glue.pf_heads_") {
        return Ok(None);
    }
    let bad = Error::BadGlue;
    if src.dt != dst.dt
        || src.shape.len() != src.stride.len()
        || dst.shape.len() != dst.stride.len()
    {
        return Err(bad);
    }
    let width: usize;
    let height: usize;
    let sp: usize;
    let dp: usize;
    let zero: usize;
    if name == "glue.pf_heads_q" {
        if src.dt != Dt::Bf16
            || src.shape.len() != 2
            || dst.shape.len() != 2
            || src.shape[0] <= 0
            || src.shape[1] <= 0
            || dst.shape[0] != src.shape[0]
            || !part(src.shape[1], dst.shape[1])
            || src.stride[1] != 1
            || dst.stride[1] != 1
            || src.stride[0] != src.shape[1]
            || dst.stride[0] != dst.shape[1]
        {
            return Err(bad);
        }
        width = to_usize(2i64.checked_mul(src.shape[1]).ok_or(bad)?)?;
        height = to_usize(src.shape[0])?;
        sp = width;
        dp = to_usize(2i64.checked_mul(dst.shape[1]).ok_or(bad)?)?;
        zero = height.checked_mul(dp).ok_or(bad)?;
    } else if name == "glue.pf_heads_sink" {
        if src.dt != Dt::F32
            || src.shape.len() != 1
            || dst.shape.len() != 1
            || !padded(src.shape[0])
            || dst.shape[0] != CORE_HEADS
            || src.stride[0] != 1
            || dst.stride[0] != 1
        {
            return Err(bad);
        }
        width = to_usize(4i64.checked_mul(src.shape[0]).ok_or(bad)?)?;
        height = 1;
        sp = width;
        dp = to_usize(4i64.checked_mul(CORE_HEADS).ok_or(bad)?)?;
        zero = dp;
    } else if name == "glue.pf_heads_out" {
        if src.dt != Dt::Bf16
            || src.shape.len() != 3
            || dst.shape.len() != 3
            || src.shape[0] <= 0
            || src.shape[1] <= 0
            || src.shape[2] <= 0
            || !part(dst.shape[0], src.shape[0])
            || src.shape[1] != dst.shape[1]
            || src.shape[2] != dst.shape[2]
            || src.stride[2] != 1
            || dst.stride[2] != 1
            || src.stride[1] != src.shape[2]
            || dst.stride[1] != dst.shape[2]
            || src.stride[0] < checked_mul(src.shape[1], src.shape[2]).ok_or(bad)?
            || dst.stride[0] < checked_mul(dst.shape[1], dst.shape[2]).ok_or(bad)?
        {
            return Err(bad);
        }
        width = to_usize(
            2i64.checked_mul(dst.shape[1])
                .and_then(|x| x.checked_mul(dst.shape[2]))
                .ok_or(bad)?,
        )?;
        height = to_usize(dst.shape[0])?;
        sp = to_usize(2i64.checked_mul(src.stride[0]).ok_or(bad)?)?;
        dp = to_usize(2i64.checked_mul(dst.stride[0]).ok_or(bad)?)?;
        zero = 0;
    } else {
        return Err(bad);
    }
    Ok(Some(GluePlan {
        zero_bytes: zero,
        src_offset: src.offset,
        dst_offset: dst.offset,
        src_pitch: sp,
        dst_pitch: dp,
        width,
        height,
    }))
}

fn to_usize(v: i64) -> Result<usize, Error> {
    usize::try_from(v).map_err(|_| Error::BadGlue)
}

fn checked_mul(a: i64, b: i64) -> Option<i64> {
    a.checked_mul(b)
}

/// Byte-equivalent host simulation of the CUDA zero and 2-D copy a
/// [`GluePlan`] describes, over the caller's full buffers.
///
/// # Errors
/// [`Error::BadGlue`] when an offset or span falls outside the buffers.
pub fn apply_host(plan: &GluePlan, src: &[u8], dst: &mut [u8]) -> Result<(), Error> {
    let bad = Error::BadGlue;
    let src_off = to_usize(plan.src_offset)?;
    let dst_off = to_usize(plan.dst_offset)?;
    if plan.zero_bytes > 0 {
        let end = dst_off.checked_add(plan.zero_bytes).ok_or(bad)?;
        dst.get_mut(dst_off..end).ok_or(bad)?.fill(0);
    }
    for row in 0..plan.height {
        let sa = src_off
            .checked_add(row.checked_mul(plan.src_pitch).ok_or(bad)?)
            .ok_or(bad)?;
        let da = dst_off
            .checked_add(row.checked_mul(plan.dst_pitch).ok_or(bad)?)
            .ok_or(bad)?;
        let se = sa.checked_add(plan.width).ok_or(bad)?;
        let de = da.checked_add(plan.width).ok_or(bad)?;
        let s = src.get(sa..se).ok_or(bad)?;
        dst.get_mut(da..de).ok_or(bad)?.copy_from_slice(s);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{CORE_HEADS, Error, apply_host, glue_plan, padded, part};
    use crate::block_calls::{Dt, Role, Tensor};

    fn call<'a>(
        name: &'a str,
        src: Tensor<'a>,
        dst: Tensor<'a>,
    ) -> Result<Option<super::GluePlan>, Error> {
        glue_plan(name, &src, &dst)
    }

    fn tensor<'a>(
        role: &'a str,
        dt: Dt,
        shape: &'a [i64],
        stride: &'a [i64],
        offset: i64,
    ) -> Tensor<'a> {
        Tensor {
            role: Role::Buf(role),
            dt,
            shape,
            stride,
            offset,
        }
    }

    fn u16_bytes(v: &[u16]) -> Vec<u8> {
        v.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    fn from_u16_bytes(b: &[u8]) -> Vec<u16> {
        b.chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect()
    }

    /// Upstream: `prefill_heads_copy_test.zig:34` "prefill heads:
    /// production copy dispatch pads finite heads and extracts pitched
    /// groups without touching guards". Labelled: safe host byte buffers
    /// stand in for the CUDA mock pointers and `apply_host` performs the
    /// copy.
    #[test]
    fn production_copy_dispatch_pads_finite_heads_and_extracts_pitched_groups() {
        assert_eq!(CORE_HEADS, 32);
        assert!(padded(16) && padded(24) && !padded(32));
        assert!(part(16, 32) && part(24, 32) && !part(20, 32));
        let source_u16: Vec<u16> = (1..=3 * 32).map(|i| i as u16).collect();
        let source = u16_bytes(&source_u16);
        let mut padded_u16 = vec![0xA5A5u16; 3 * 64 + 16];
        let mut padded = u16_bytes(&padded_u16);
        let src = tensor("source", Dt::Bf16, &[3, 32], &[32, 1], 0);
        let dst = tensor("padded", Dt::Bf16, &[3, 64], &[64, 1], 16);
        let plan = call("glue.pf_heads_q", src, dst).unwrap().unwrap();
        apply_host(&plan, &source, &mut padded).unwrap();
        padded_u16 = from_u16_bytes(&padded);
        for row in 0..3 {
            assert_eq!(
                &padded_u16[8 + row * 64..8 + row * 64 + 32],
                &source_u16[row * 32..row * 32 + 32]
            );
            assert!(
                padded_u16[8 + row * 64 + 32..8 + row * 64 + 64]
                    .iter()
                    .all(|&x| x == 0)
            );
        }
        assert!(padded_u16[..8].iter().all(|&x| x == 0xA5A5));
        assert!(
            padded_u16[padded_u16.len() - 8..]
                .iter()
                .all(|&x| x == 0xA5A5)
        );

        let sink: Vec<f32> = (0..16).map(|i| i as f32 - 8.0).collect();
        let mut sink32 = [99.0f32; 36];
        let sink_bytes: Vec<u8> = sink.iter().flat_map(|x| x.to_le_bytes()).collect();
        let mut sink32_bytes: Vec<u8> = sink32.iter().flat_map(|x| x.to_le_bytes()).collect();
        let src = tensor("sink", Dt::F32, &[16], &[1], 0);
        let dst = tensor("sink32", Dt::F32, &[32], &[1], 8);
        let plan = call("glue.pf_heads_sink", src, dst).unwrap().unwrap();
        apply_host(&plan, &sink_bytes, &mut sink32_bytes).unwrap();
        for (i, chunk) in sink32_bytes.chunks_exact(4).enumerate() {
            sink32[i] = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        }
        assert_eq!(&sink32[2..18], &sink[..]);
        assert!(sink32[18..34].iter().all(|&x| x == 0.0));
        assert!(sink32[0] == 99.0 && sink32[35] == 99.0);

        let full_u16: Vec<u16> = (0..4 * 11 * 16).map(|i| i as u16).collect();
        let full = u16_bytes(&full_u16);
        let mut real_u16 = vec![0xA5A5u16; 2 * 11 * 16];
        let mut real = u16_bytes(&real_u16);
        let src = tensor("full", Dt::Bf16, &[4, 5, 16], &[11 * 16, 16, 1], 3 * 16 * 2);
        let dst = tensor("real", Dt::Bf16, &[2, 5, 16], &[11 * 16, 16, 1], 3 * 16 * 2);
        let plan = call("glue.pf_heads_out", src, dst).unwrap().unwrap();
        assert_eq!(plan.zero_bytes, 0);
        apply_host(&plan, &full, &mut real).unwrap();
        real_u16 = from_u16_bytes(&real);
        for (i, &value) in real_u16.iter().enumerate() {
            let row = (i / 16) % 11;
            let want = if (3..8).contains(&row) {
                full_u16[i]
            } else {
                0xA5A5
            };
            assert_eq!(value, want);
        }
    }

    /// Upstream: `prefill_heads_copy_test.zig:119` "prefill heads:
    /// three-quarter copies pad twenty-four heads and extract three of four
    /// groups".
    #[test]
    fn three_quarter_copies_pad_twenty_four_heads_and_extract_three_groups() {
        let source_u16: Vec<u16> = (1..=3 * 48).map(|i| i as u16).collect();
        let source = u16_bytes(&source_u16);
        let mut padded_u16 = vec![0xA5A5u16; 3 * 64 + 16];
        let mut padded = u16_bytes(&padded_u16);
        let src = tensor("source", Dt::Bf16, &[3, 48], &[48, 1], 0);
        let dst = tensor("padded", Dt::Bf16, &[3, 64], &[64, 1], 16);
        let plan = call("glue.pf_heads_q", src, dst).unwrap().unwrap();
        apply_host(&plan, &source, &mut padded).unwrap();
        padded_u16 = from_u16_bytes(&padded);
        for row in 0..3 {
            assert_eq!(
                &padded_u16[8 + row * 64..8 + row * 64 + 48],
                &source_u16[row * 48..row * 48 + 48]
            );
            assert!(
                padded_u16[8 + row * 64 + 48..8 + row * 64 + 64]
                    .iter()
                    .all(|&x| x == 0)
            );
        }
        assert!(padded_u16[..8].iter().all(|&x| x == 0xA5A5));
        assert!(
            padded_u16[padded_u16.len() - 8..]
                .iter()
                .all(|&x| x == 0xA5A5)
        );

        let sink: Vec<f32> = (0..24).map(|i| i as f32 - 12.0).collect();
        let mut sink32 = [99.0f32; 36];
        let sink_bytes: Vec<u8> = sink.iter().flat_map(|x| x.to_le_bytes()).collect();
        let mut sink32_bytes: Vec<u8> = sink32.iter().flat_map(|x| x.to_le_bytes()).collect();
        let src = tensor("sink", Dt::F32, &[24], &[1], 0);
        let dst = tensor("sink32", Dt::F32, &[32], &[1], 8);
        let plan = call("glue.pf_heads_sink", src, dst).unwrap().unwrap();
        apply_host(&plan, &sink_bytes, &mut sink32_bytes).unwrap();
        for (i, chunk) in sink32_bytes.chunks_exact(4).enumerate() {
            sink32[i] = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        }
        assert_eq!(&sink32[2..26], &sink[..]);
        assert!(sink32[26..34].iter().all(|&x| x == 0.0));
        assert!(sink32[0] == 99.0 && sink32[35] == 99.0);

        let full_u16: Vec<u16> = (0..4 * 11 * 16).map(|i| i as u16).collect();
        let full = u16_bytes(&full_u16);
        let mut real_u16 = vec![0xA5A5u16; 3 * 11 * 16];
        let mut real = u16_bytes(&real_u16);
        let src = tensor("full", Dt::Bf16, &[4, 5, 16], &[11 * 16, 16, 1], 3 * 16 * 2);
        let dst = tensor("real", Dt::Bf16, &[3, 5, 16], &[11 * 16, 16, 1], 3 * 16 * 2);
        let plan = call("glue.pf_heads_out", src, dst).unwrap().unwrap();
        apply_host(&plan, &full, &mut real).unwrap();
        real_u16 = from_u16_bytes(&real);
        for (i, &value) in real_u16.iter().enumerate() {
            let row = (i / 16) % 11;
            let want = if (3..8).contains(&row) {
                full_u16[i]
            } else {
                0xA5A5
            };
            assert_eq!(value, want);
        }
    }

    /// Upstream: `prefill_heads_copy_test.zig:167` "prefill heads: the
    /// copies refuse head counts other than sixteen and twenty-four of
    /// thirty-two".
    #[test]
    fn the_copies_refuse_head_counts_other_than_sixteen_and_twenty_four() {
        for cols in [40i64, 64] {
            let ss = [1, cols];
            let sst = [cols, 1];
            let ds = [1, 64];
            let dst_st = [64, 1];
            let src = tensor("a", Dt::Bf16, &ss, &sst, 0);
            let dst = tensor("b", Dt::Bf16, &ds, &dst_st, 0);
            assert_eq!(call("glue.pf_heads_q", src, dst), Err(Error::BadGlue));
        }
        for n in [8i64, 20, 32] {
            let ss = [n];
            let ds = [32i64];
            let st = [1i64];
            let src = tensor("a", Dt::F32, &ss, &st, 0);
            let dst = tensor("b", Dt::F32, &ds, &st, 0);
            assert_eq!(call("glue.pf_heads_sink", src, dst), Err(Error::BadGlue));
        }
        for g in [1i64, 4] {
            let ss = [4i64, 2, 8];
            let ds = [g, 2, 8];
            let st = [16i64, 8, 1];
            let src = tensor("a", Dt::Bf16, &ss, &st, 0);
            let dst = tensor("b", Dt::Bf16, &ds, &st, 0);
            assert_eq!(call("glue.pf_heads_out", src, dst), Err(Error::BadGlue));
        }
        let src = tensor("a", Dt::Bf16, &[1, 32], &[32, 1], 0);
        let dst = tensor("b", Dt::Bf16, &[1, 64], &[64, 1], 0);
        assert_eq!(call("glue.other", src, dst), Ok(None));
    }
}
