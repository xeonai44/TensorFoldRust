//! Padded prefill heads (four ranks of 16 heads / three ranks of 24 heads lead
//! the unchanged 32-head prefill core's group-major layout).
//!
//! Host port of `zig/src/families/deepseek_v41/prefill_heads.zig` (82 lines):
//! [`CORE_HEADS`], [`padded`] (`:9`), [`part`] (`:15`), the emitter metadata
//! of `query`/`sink`/`extract` (`:20`-`:32`), and the copy dispatcher's host
//! validation and plan ([`plan_glue`], `:35`-`:82`) with a safe host copy
//! executor [`apply`] for the three CUDA-mock walks of
//! `prefill_heads_copy_test.zig` (`:25`, `:101`, `:169`).
//!
//! Device blocker: the actual `cuMemsetD8Async`/`cuMemcpy2DAsync_v2` calls and
//! `Runner`/`Device` pointers are CUDA driver execution; [`apply`] performs
//! the identical `Memcpy2D` plan on host buffers (the mock's memcpy/memset)
//! with no `unsafe`. The emitter walks of `prefill_heads_test.zig` (`:45`,
//! `:70`) need the unported full prefill emitter and stay documented gaps;
//! their metadata expectations (roles, dtypes, shapes, plan bytes) are pinned
//! in the unit test here.
//!
//! Labelled adaptation: the CUDA-mock globals (`Mock.copies`/`Mock.zeros`/
//! `Mock.fail` and pointer `external` tables) become owned host byte buffers
//! and a [`Counters`] result; `NotReady` is returned by a simulated copy
//! failure before the bad-stride `BadGlue` refusal.

use crate::block_calls::{Arg, Call, Dt, Role, Tensor};

/// The core's head count (`prefill_heads.zig:8  core_heads`).
pub const CORE_HEADS: i64 = 32;

/// Roles the emitter's helpers allocate (`prefill_heads.zig:21`, `:27`).
pub const Q32_ROLE: &str = "L.pf.q32";
pub const SINK32_ROLE: &str = "L.pf.sink32";
pub const QUERY_GLUE: &str = "glue.pf_heads_q";
pub const SINK_GLUE: &str = "glue.pf_heads_sink";
pub const OUT_GLUE: &str = "glue.pf_heads_out";

/// A rank whose heads go through the padded core: four ranks (16 heads) and
/// three ranks' 24-head shares (`prefill_heads.zig:11  padded`).
#[must_use]
pub fn padded(heads: i64) -> bool {
    heads == 16 || heads == 24
}

/// `real` of `full` as a whole ratio the copies accept: a half (16 of 32) or
/// three quarters (24 of 32) (`prefill_heads.zig:16  part`).
#[must_use]
pub fn part(real: i64, full: i64) -> bool {
    real > 0 && (2 * real == full || 4 * real == 3 * full)
}

/// The padded query buffer `query` allocates and hands to `glue.pf_heads_q`
/// (`prefill_heads.zig:20`: `e.buf("L.pf.q32", .{}, .bf16, &.{e.n,
/// core_heads * hd})`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BufMeta {
    pub role: &'static str,
    pub dt: Dt,
    pub shape: [i64; 2],
}

/// Host metadata of `query`'s buffer for `n` rows and head dimension `hd`.
#[must_use]
pub fn query_meta(n: i64, hd: i64) -> BufMeta {
    BufMeta {
        role: Q32_ROLE,
        dt: Dt::Bf16,
        shape: [n, CORE_HEADS * hd],
    }
}

/// Host metadata of `sink`'s buffer: `[core_heads]` f32 in `L.pf.sink32`
/// (`prefill_heads.zig:27`).
#[must_use]
pub fn sink_meta() -> BufMeta {
    BufMeta {
        role: SINK32_ROLE,
        dt: Dt::F32,
        shape: [CORE_HEADS, 0],
    }
}

/// Why a prefill-heads copy is refused (`prefill_heads.zig`'s inferred error
/// set plus the copy failure the CUDA mock returns).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadGlue,
    NotReady,
}

impl Error {
    pub fn name(self) -> &'static str {
        match self {
            Error::BadGlue => "BadGlue",
            Error::NotReady => "NotReady",
        }
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::error::Error for Error {}

/// One validated prefill-heads copy (`width`/`height`/`src_pitch`/
/// `dst_pitch`/`zero` of `prefill_heads.zig:44`-`:79`), plus the tensors'
/// byte offsets from their role bases.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CopyPlan {
    pub kind: Kind,
    /// Bytes copied a row.
    pub width: u64,
    pub height: u64,
    pub src_pitch: u64,
    pub dst_pitch: u64,
    /// Leading bytes zeroed at the destination (0: no memset).
    pub zero: u64,
    pub src_offset: u64,
    pub dst_offset: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Query,
    Sink,
    Out,
}

/// The host validation of `glue` (`prefill_heads.zig:35`-`:79`).
///
/// # Errors
/// [`Error::BadGlue`] when the call is not a valid prefill-heads glue copy.
pub fn plan_glue(c: &Call<'_>) -> Result<CopyPlan, Error> {
    if !c.name.starts_with("glue.pf_heads_") {
        return Err(Error::BadGlue);
    }
    if c.args.len() != 2 {
        return Err(Error::BadGlue);
    }
    let (src, dst) = match (&c.args[0].arg, &c.args[1].arg) {
        (Arg::T(s), Arg::T(d)) => (*s, *d),
        _ => return Err(Error::BadGlue),
    };
    if src.dt != dst.dt || src.shape.len() != src.stride.len() || dst.shape.len() != dst.stride.len() {
        return Err(Error::BadGlue);
    }
    let width: u64;
    let height: u64;
    let sp: u64;
    let dp: u64;
    let zero: u64;
    let kind;
    if c.name == QUERY_GLUE {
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
            return Err(Error::BadGlue);
        }
        width = 2 * src.shape[1] as u64;
        height = src.shape[0] as u64;
        sp = width;
        dp = 2 * dst.shape[1] as u64;
        zero = height * dp;
        kind = Kind::Query;
    } else if c.name == SINK_GLUE {
        if src.dt != Dt::F32
            || src.shape.len() != 1
            || dst.shape.len() != 1
            || !padded(src.shape[0])
            || dst.shape[0] != CORE_HEADS
            || src.stride[0] != 1
            || dst.stride[0] != 1
        {
            return Err(Error::BadGlue);
        }
        width = 4 * src.shape[0] as u64;
        height = 1;
        sp = width;
        dp = 4 * CORE_HEADS as u64;
        zero = dp;
        kind = Kind::Sink;
    } else if c.name == OUT_GLUE {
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
            || src.stride[0] < src.shape[1] * src.shape[2]
            || dst.stride[0] < dst.shape[1] * dst.shape[2]
        {
            return Err(Error::BadGlue);
        }
        width = 2 * (dst.shape[1] * dst.shape[2]) as u64;
        height = dst.shape[0] as u64;
        sp = 2 * src.stride[0] as u64;
        dp = 2 * dst.stride[0] as u64;
        zero = 0;
        kind = Kind::Out;
    } else {
        return Err(Error::BadGlue);
    }
    let src_offset = u64::try_from(src.offset).map_err(|_| Error::BadGlue)?;
    let dst_offset = u64::try_from(dst.offset).map_err(|_| Error::BadGlue)?;
    Ok(CopyPlan {
        kind,
        width,
        height,
        src_pitch: sp,
        dst_pitch: dp,
        zero,
        src_offset,
        dst_offset,
    })
}

/// Counters of a host copy execution (the CUDA mock's `Mock.copies`/`zeros`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counters {
    pub copies: u64,
    pub zeros: u64,
}

/// The role base addresses a call names, resolved to host slices by the
/// caller. `fail` simulates the mock's `cuMemcpy2DAsync_v2` error.
fn bump(counters: &mut Counters, plan: &CopyPlan, src: &[u8], dst: &mut [u8], fail: bool) -> Result<(), Error> {
    let src_off = plan.src_offset as usize;
    let dst_off = plan.dst_offset as usize;
    if plan.zero != 0 {
        counters.zeros += 1;
        let end = dst_off.checked_add(plan.zero as usize).ok_or(Error::NotReady)?;
        if end > dst.len() {
            return Err(Error::NotReady);
        }
        dst[dst_off..end].fill(0);
    }
    counters.copies += 1;
    if fail {
        return Err(Error::NotReady);
    }
    for row in 0..plan.height {
        let so = src_off
            .checked_add((row * plan.src_pitch) as usize)
            .ok_or(Error::NotReady)?;
        let do_ = dst_off
            .checked_add((row * plan.dst_pitch) as usize)
            .ok_or(Error::NotReady)?;
        let se = so.checked_add(plan.width as usize).ok_or(Error::NotReady)?;
        let de = do_.checked_add(plan.width as usize).ok_or(Error::NotReady)?;
        if se > src.len() || de > dst.len() {
            return Err(Error::NotReady);
        }
        dst[do_..de].copy_from_slice(&src[so..se]);
    }
    Ok(())
}

/// Runs a validated plan against host buffers (the mock memcpy/memset); a
/// `fail` flag returns [`Error::NotReady`] after counting the copy, matching
/// the mock's `copies += 1; if (fail) return error_not_ready`.
///
/// # Errors
/// [`Error::BadGlue`] for an invalid plan, [`Error::NotReady`] for the
/// simulated copy failure or a buffer bounds violation.
pub fn apply(
    plan: &CopyPlan,
    src: &[u8],
    dst: &mut [u8],
    fail: bool,
    counters: &mut Counters,
) -> Result<(), Error> {
    bump(counters, plan, src, dst, fail)
}

/// Validates and executes one glue call on host buffers (`forward_prefill_glue
/// .glueOne` through `prefill_heads.glue`, `prefill_heads.zig:35`).
///
/// # Errors
/// [`Error::BadGlue`] for a refused call, [`Error::NotReady`] on simulated
/// copy failure.
pub fn glue_one(
    c: &Call<'_>,
    src: &[u8],
    dst: &mut [u8],
    fail: bool,
    counters: &mut Counters,
) -> Result<(), Error> {
    let plan = plan_glue(c)?;
    apply(&plan, src, dst, fail, counters)
}

fn role_of<'a>(a: &Arg<'a>) -> Option<&'a str> {
    match a {
        Arg::T(t) | Arg::OpaqueTable(t) => match t.role {
            Role::Buf(b) => Some(b),
            _ => None,
        },
        _ => None,
    }
}

/// Whether the call's two arguments name the expected host buffers (test
/// helper mirroring `r.external` role registration).
#[must_use]
pub fn roles<'a>(c: &Call<'a>) -> (Option<&'a str>, Option<&'a str>) {
    if c.args.len() != 2 {
        return (None, None);
    }
    (role_of(&c.args[0].arg), role_of(&c.args[1].arg))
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
    use super::*;
    use crate::block_calls::{Named, Tensor};

    fn call<'a>(name: &'a str, args: &'a [Named<'a>]) -> Call<'a> {
        Call {
            glue: true,
            name,
            args,
            ..Call::default()
        }
    }

    fn tensor_at<'a>(role: &'a str, dt: Dt, shape: &'a [i64], stride: &'a [i64], offset: i64) -> Tensor<'a> {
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

    fn f32_bytes(v: &[f32]) -> Vec<u8> {
        v.iter().flat_map(|x| x.to_le_bytes()).collect()
    }

    /// Port-added: `padded`/`part` and the emitter helper metadata
    /// (`prefill_heads.zig:8`-`:32`), including the plan byte expectations
    /// of `prefill_heads_test.zig:45` (q32 at 17 rows, hd 512: 557,056 bytes;
    /// sink32 128; out shape [4, 17, 4096] 557,056).
    #[test]
    fn padded_heads_and_emitter_metadata_match_the_prefill_walks() {
        assert!(padded(16));
        assert!(padded(24));
        assert!(!padded(8));
        assert!(!padded(20));
        assert!(!padded(32));
        assert!(part(16, 32));
        assert!(part(24, 32));
        assert!(!part(32, 32));
        assert!(!part(8, 32));
        assert!(!part(0, 0));
        let q = query_meta(17, 512);
        assert_eq!(q.role, "L.pf.q32");
        assert_eq!(q.dt, Dt::Bf16);
        assert_eq!(q.shape, [17, 16_384]);
        let q_bytes = q.shape[0] as u64 * q.shape[1] as u64 * 2;
        assert_eq!(q_bytes, 557_056);
        let s = sink_meta();
        assert_eq!(s.role, "L.pf.sink32");
        assert_eq!(s.dt, Dt::F32);
        assert_eq!(s.shape[0], 32);
        assert_eq!(s.shape[0] as u64 * 4, 128);
        assert_eq!(OUT_GLUE, "glue.pf_heads_out");
        // second emitter walk: 33 + 17 = 50 rows, q32 [50, 16384] bf16
        assert_eq!(query_meta(50, 512).shape, [50, 16_384]);
    }

    /// Mirrors `prefill_heads_copy_test.zig:25 test "prefill heads: production
    /// copy dispatch pads finite heads and extracts pitched groups without
    /// touching guards"`.
    #[test]
    fn copy_dispatch_pads_finite_heads_and_extracts_pitched_groups_without_guards() {
        let mut counters = Counters::default();
        // source 3 x 32 bf16, padded 3 x 64 + 16 guard, offset 16 bytes (8 u16)
        let source_u16: Vec<u16> = (1..=3 * 32).map(|i| i as u16).collect();
        let mut padded_u16: Vec<u16> = vec![0xA5A5; 3 * 64 + 16];
        let args = [
            Named {
                name: "src",
                arg: Arg::T(tensor_at("source", Dt::Bf16, &[3, 32], &[32, 1], 0)),
            },
            Named {
                name: "dst",
                arg: Arg::T(tensor_at("padded", Dt::Bf16, &[3, 64], &[64, 1], 16)),
            },
        ];
        let c = call(QUERY_GLUE, &args);
        assert_eq!(roles(&c), (Some("source"), Some("padded")));
        let mut src = u16_bytes(&source_u16);
        let mut dst = u16_bytes(&padded_u16);
        glue_one(&c, &src, &mut dst, false, &mut counters).unwrap();
        padded_u16 = dst
            .chunks_exact(2)
            .map(|p| u16::from_le_bytes([p[0], p[1]]))
            .collect();
        for row in 0..3 {
            assert_eq!(
                &padded_u16[8 + row * 64..][..32],
                &source_u16[row * 32..][..32]
            );
            assert!(padded_u16[8 + row * 64 + 32..][..32]
                .iter()
                .all(|x| *x == 0));
        }
        assert!(padded_u16[..8].iter().all(|x| *x == 0xA5A5));
        assert!(padded_u16[padded_u16.len() - 8..]
            .iter()
            .all(|x| *x == 0xA5A5));

        // sink 16 f32 -> sink32 32 f32 offset 8 bytes (2 f32), guards 99
        let sink: Vec<f32> = (0..16).map(|i| i as f32 - 8.0).collect();
        let mut sink32: Vec<f32> = vec![99.0; 36];
        let args = [
            Named {
                name: "src",
                arg: Arg::T(tensor_at("sink", Dt::F32, &[16], &[1], 0)),
            },
            Named {
                name: "dst",
                arg: Arg::T(tensor_at("sink32", Dt::F32, &[32], &[1], 8)),
            },
        ];
        let c = call(SINK_GLUE, &args);
        src = f32_bytes(&sink);
        dst = f32_bytes(&sink32);
        glue_one(&c, &src, &mut dst, false, &mut counters).unwrap();
        sink32 = dst
            .chunks_exact(4)
            .map(|p| f32::from_le_bytes([p[0], p[1], p[2], p[3]]))
            .collect();
        assert_eq!(&sink32[2..18], &sink[..]);
        assert!(sink32[18..34].iter().all(|x| *x == 0.0));
        assert_eq!((sink32[0], sink32[35]), (99.0, 99.0));

        // full [4, 5, 16] in stride [11*16, 16, 1] offset 96 bytes -> real
        // [2, 5, 16] same stride and offset, guarded 0xA5A5.
        let full_u16: Vec<u16> = (0..4 * 11 * 16).map(|i| i as u16).collect();
        let mut real_u16: Vec<u16> = vec![0xA5A5; 2 * 11 * 16];
        let args = [
            Named {
                name: "src",
                arg: Arg::T(tensor_at(
                    "full",
                    Dt::Bf16,
                    &[4, 5, 16],
                    &[11 * 16, 16, 1],
                    3 * 16 * 2,
                )),
            },
            Named {
                name: "dst",
                arg: Arg::T(tensor_at(
                    "real",
                    Dt::Bf16,
                    &[2, 5, 16],
                    &[11 * 16, 16, 1],
                    3 * 16 * 2,
                )),
            },
        ];
        let c = call(OUT_GLUE, &args);
        src = u16_bytes(&full_u16);
        dst = u16_bytes(&real_u16);
        glue_one(&c, &src, &mut dst, false, &mut counters).unwrap();
        real_u16 = dst
            .chunks_exact(2)
            .map(|p| u16::from_le_bytes([p[0], p[1]]))
            .collect();
        for (i, value) in real_u16.iter().enumerate() {
            let row = (i / 16) % 11;
            assert_eq!(
                *value,
                if (3..8).contains(&row) {
                    full_u16[i]
                } else {
                    0xA5A5
                }
            );
        }
        assert_eq!(counters.copies, 3);
        assert_eq!(counters.zeros, 2);
        // a failed copy is NotReady; the bad stride is BadGlue and does not
        // count as a copy (the bad call fails validation before copying).
        let mut bad_fail_dst = dst.clone();
        assert_eq!(
            glue_one(&c, &src, &mut bad_fail_dst, true, &mut counters),
            Err(Error::NotReady)
        );
        let bad_args = [
            args[0],
            Named {
                name: "dst",
                arg: Arg::T(tensor_at(
                    "real",
                    Dt::Bf16,
                    &[2, 5, 16],
                    &[1, 16, 1],
                    3 * 16 * 2,
                )),
            },
        ];
        let bad = call(OUT_GLUE, &bad_args);
        let mut bad_dst = dst.clone();
        assert_eq!(
            glue_one(&bad, &src, &mut bad_dst, false, &mut counters),
            Err(Error::BadGlue)
        );
        assert_eq!(counters.copies, 4);
    }

    /// Mirrors `prefill_heads_copy_test.zig:101 test "prefill heads:
    /// three-quarter copies pad twenty-four heads and extract three of four
    /// groups"`.
    #[test]
    fn copy_dispatch_pads_twenty_four_heads_and_extracts_three_of_four_groups() {
        let mut counters = Counters::default();
        let source_u16: Vec<u16> = (1..=3 * 48).map(|i| i as u16).collect();
        let mut padded_u16: Vec<u16> = vec![0xA5A5; 3 * 64 + 16];
        let args = [
            Named {
                name: "src",
                arg: Arg::T(tensor_at("source", Dt::Bf16, &[3, 48], &[48, 1], 0)),
            },
            Named {
                name: "dst",
                arg: Arg::T(tensor_at("padded", Dt::Bf16, &[3, 64], &[64, 1], 16)),
            },
        ];
        let c = call(QUERY_GLUE, &args);
        let src = u16_bytes(&source_u16);
        let mut dst = u16_bytes(&padded_u16);
        glue_one(&c, &src, &mut dst, false, &mut counters).unwrap();
        padded_u16 = dst
            .chunks_exact(2)
            .map(|p| u16::from_le_bytes([p[0], p[1]]))
            .collect();
        for row in 0..3 {
            assert_eq!(
                &padded_u16[8 + row * 64..][..48],
                &source_u16[row * 48..][..48]
            );
            assert!(padded_u16[8 + row * 64 + 48..][..16]
                .iter()
                .all(|x| *x == 0));
        }
        assert!(padded_u16[..8].iter().all(|x| *x == 0xA5A5));
        assert!(padded_u16[padded_u16.len() - 8..]
            .iter()
            .all(|x| *x == 0xA5A5));

        let sink: Vec<f32> = (0..24).map(|i| i as f32 - 12.0).collect();
        let mut sink32: Vec<f32> = vec![99.0; 36];
        let args = [
            Named {
                name: "src",
                arg: Arg::T(tensor_at("sink", Dt::F32, &[24], &[1], 0)),
            },
            Named {
                name: "dst",
                arg: Arg::T(tensor_at("sink32", Dt::F32, &[32], &[1], 8)),
            },
        ];
        let c = call(SINK_GLUE, &args);
        let src = f32_bytes(&sink);
        let mut dst = f32_bytes(&sink32);
        glue_one(&c, &src, &mut dst, false, &mut counters).unwrap();
        sink32 = dst
            .chunks_exact(4)
            .map(|p| f32::from_le_bytes([p[0], p[1], p[2], p[3]]))
            .collect();
        assert_eq!(&sink32[2..26], &sink[..]);
        assert!(sink32[26..34].iter().all(|x| *x == 0.0));
        assert_eq!((sink32[0], sink32[35]), (99.0, 99.0));

        let full_u16: Vec<u16> = (0..4 * 11 * 16).map(|i| i as u16).collect();
        let mut real_u16: Vec<u16> = vec![0xA5A5; 3 * 11 * 16];
        let args = [
            Named {
                name: "src",
                arg: Arg::T(tensor_at(
                    "full",
                    Dt::Bf16,
                    &[4, 5, 16],
                    &[11 * 16, 16, 1],
                    3 * 16 * 2,
                )),
            },
            Named {
                name: "dst",
                arg: Arg::T(tensor_at(
                    "real",
                    Dt::Bf16,
                    &[3, 5, 16],
                    &[11 * 16, 16, 1],
                    3 * 16 * 2,
                )),
            },
        ];
        let c = call(OUT_GLUE, &args);
        let src = u16_bytes(&full_u16);
        let mut dst = u16_bytes(&real_u16);
        glue_one(&c, &src, &mut dst, false, &mut counters).unwrap();
        real_u16 = dst
            .chunks_exact(2)
            .map(|p| u16::from_le_bytes([p[0], p[1]]))
            .collect();
        for (i, value) in real_u16.iter().enumerate() {
            let row = (i / 16) % 11;
            assert_eq!(
                *value,
                if (3..8).contains(&row) {
                    full_u16[i]
                } else {
                    0xA5A5
                }
            );
        }
        assert_eq!(counters.copies, 3);
        assert_eq!(counters.zeros, 2);
    }

    /// Mirrors `prefill_heads_copy_test.zig:169 test "prefill heads: the copies
    /// refuse head counts other than sixteen and twenty-four of thirty-two"`.
    #[test]
    fn copies_refuse_head_counts_other_than_sixteen_or_twenty_four() {
        let mut counters = Counters::default();
        let src = [0u8; 4 * 64 * 2];
        let mut dst = [0u8; 4 * 64 * 2];
        for cols in [40i64, 64] {
            let sshape = [1i64, cols];
            let sstride = [cols, 1i64];
            let dshape = [1i64, 64];
            let dstride = [64i64, 1];
            let args = [
                Named {
                    name: "src",
                    arg: Arg::T(tensor_at("a", Dt::Bf16, &sshape, &sstride, 0)),
                },
                Named {
                    name: "dst",
                    arg: Arg::T(tensor_at("b", Dt::Bf16, &dshape, &dstride, 0)),
                },
            ];
            let c = call(QUERY_GLUE, &args);
            assert_eq!(glue_one(&c, &src, &mut dst, false, &mut counters), Err(Error::BadGlue));
        }
        for n in [8i64, 20, 32] {
            let ssh = [n];
            let dsh = [32i64];
            let one = [1i64];
            let args = [
                Named {
                    name: "src",
                    arg: Arg::T(tensor_at("a", Dt::F32, &ssh, &one, 0)),
                },
                Named {
                    name: "dst",
                    arg: Arg::T(tensor_at("b", Dt::F32, &dsh, &one, 0)),
                },
            ];
            let c = call(SINK_GLUE, &args);
            assert_eq!(glue_one(&c, &src, &mut dst, false, &mut counters), Err(Error::BadGlue));
        }
        for g in [1i64, 4] {
            let sshape = [4i64, 2, 8];
            let dshape = [g, 2, 8];
            let stride = [16i64, 8, 1];
            let args = [
                Named {
                    name: "src",
                    arg: Arg::T(tensor_at("a", Dt::Bf16, &sshape, &stride, 0)),
                },
                Named {
                    name: "dst",
                    arg: Arg::T(tensor_at("b", Dt::Bf16, &dshape, &stride, 0)),
                },
            ];
            let c = call(OUT_GLUE, &args);
            assert_eq!(glue_one(&c, &src, &mut dst, false, &mut counters), Err(Error::BadGlue));
        }
        assert_eq!(counters.copies, 0);
        assert_eq!(counters.zeros, 0);
        // non-pf_heads glue is not this dispatcher's
        let args = [
            Named {
                name: "src",
                arg: Arg::T(tensor_at("a", Dt::Bf16, &[1], &[1], 0)),
            },
            Named {
                name: "dst",
                arg: Arg::T(tensor_at("b", Dt::Bf16, &[1], &[1], 0)),
            },
        ];
        let c = call("glue.other", &args);
        assert_eq!(plan_glue(&c), Err(Error::BadGlue));
    }
}

#[cfg(test)]
mod glue_plan_tests {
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
