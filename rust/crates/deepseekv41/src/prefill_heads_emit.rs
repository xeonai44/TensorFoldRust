//! Host emitter metadata for `prefill_heads.zig` (`query`, `sink`, `extract`)
//! and the padded-head walks of `prefill_heads_test.zig` / `world3_emit_test.zig`
//! at the metadata/copy-plan level.
//!
//! Host subset of `zig/src/families/deepseek_v41/prefill_heads.zig` (82
//! lines): the three emitter helpers (`:21`-`:35`) translated into owned
//! [`HeadCallMeta`] values (role, dtype, shape, stride, offset of source and
//! destination) validated through the ported `prefill_heads::glue_plan`
//! (`:38`-`:82`). [`extract_views`] mirrors the padded core's output/dest
//! view metadata of `block_prefill_attn.zig:322`-`:352` (`L.pf.o32` ->
//! `L.o`) that `prefill_heads_test.zig:63` walks.
//!
//! Device/emitter gaps: the actual `Emitter`/`prefill_heads_check` CUDA
//! harness (`cuMemsetD8Async`/`cuMemcpy2DAsync_v2` launches, `_fused` Triton
//! launch, AOT set load) is CUDA driver execution and stays unported; the
//! full `block_prefill.emitPrefill`/`emitMulti` call streams stay blocked on
//! the unported call emitter. These host walks pin the exact sizes, shapes,
//! strides, offsets, copy geometry and padded ratios the iterator tests
//! assert (`prefill_heads_test.zig:26`, `:63`; `world3_emit_test.zig:86`).
//!
//! Labelled adaptations: emitter `Arg`/`Call` borrows role strings and
//! shapes, so own [`TensorMeta`]/[`HeadCallMeta`] carry owned `String`/`Vec`
//! values and convert back to borrowed `Tensor` slices only inside
//! [`plan_meta`]; `query`'s source role defaults to the caller-supplied
//! `"L.q"` as `block_prefill_attn.zig:278` allocates it, and `sink`'s real
//! role is caller-supplied (a weight role in the emitter); `_fused`'s grid
//! `[n, H / BMQ, 1]` is checked in tests from `block_prefill::BMQ`.

use crate::block_calls::{Dt, Role, Tensor};
use crate::prefill_heads::{
    self, CORE_HEADS, Error, GluePlan, OUT_GLUE, Q32_ROLE, QUERY_GLUE, SINK_GLUE, SINK32_ROLE,
};

/// A tensor's host metadata matching `block_calls.Tensor` with owned storage.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TensorMeta {
    pub role: String,
    pub dt: Dt,
    pub shape: Vec<i64>,
    pub stride: Vec<i64>,
    pub offset: i64,
}

/// One validated prefill-heads glue call's host metadata.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HeadCallMeta {
    pub name: &'static str,
    pub src: TensorMeta,
    pub dst: TensorMeta,
}

/// The padded query call (`prefill_heads.zig:21 query`):
/// `glue.pf_heads_q` copying `q` `[n, real_heads * hd]` bf16 into
/// `L.pf.q32` `[n, 32 * hd]` bf16, zeroing the padded heads.
///
/// # Errors
/// [`Error::BadGlue`] if the copy geometry is refused by
/// `prefill_heads::glue_plan`.
pub fn query_call(
    n: i64,
    hd: i64,
    real_heads: i64,
    q_role: &str,
    q_offset: i64,
) -> Result<HeadCallMeta, Error> {
    let src_cols = real_heads.checked_mul(hd).ok_or(Error::BadGlue)?;
    let dst_cols = CORE_HEADS.checked_mul(hd).ok_or(Error::BadGlue)?;
    Ok(HeadCallMeta {
        name: QUERY_GLUE,
        src: TensorMeta {
            role: q_role.to_owned(),
            dt: Dt::Bf16,
            shape: vec![n, src_cols],
            stride: vec![src_cols, 1],
            offset: q_offset,
        },
        dst: TensorMeta {
            role: Q32_ROLE.to_owned(),
            dt: Dt::Bf16,
            shape: vec![n, dst_cols],
            stride: vec![dst_cols, 1],
            offset: 0,
        },
    })
}

/// The padded sink call (`prefill_heads.zig:27 sink`): `glue.pf_heads_sink`
/// copying `real_heads` f32 sink weights into `L.pf.sink32` `[32]` f32,
/// zeroing the padded entries.
pub fn sink_call(real_heads: i64, real_role: &str, real_offset: i64) -> HeadCallMeta {
    HeadCallMeta {
        name: SINK_GLUE,
        src: TensorMeta {
            role: real_role.to_owned(),
            dt: Dt::F32,
            shape: vec![real_heads],
            stride: vec![1],
            offset: real_offset,
        },
        dst: TensorMeta {
            role: SINK32_ROLE.to_owned(),
            dt: Dt::F32,
            shape: vec![CORE_HEADS],
            stride: vec![1],
            offset: 0,
        },
    }
}

/// The padded output extraction call (`prefill_heads.zig:33 extract`):
/// `glue.pf_heads_out` copying the rank's leading groups from the core's
/// `[4, rows, hg * hd]` output into `L.o`'s `[groups, rows, hg * hd]`.
///
/// # Errors
/// [`Error::BadGlue`] when `real_heads`/`groups`/`total`/`hd` do not tile
/// the 32-head core or an offset overflows.
pub fn extract_views(
    groups: u32,
    real_heads: i64,
    rows: i64,
    total: i64,
    hd: i64,
    row0: i64,
) -> Result<HeadCallMeta, Error> {
    let bad = Error::BadGlue;
    if groups == 0 || real_heads <= 0 || hd <= 0 || rows <= 0 || total <= 0 || row0 < 0 {
        return Err(bad);
    }
    if real_heads % i64::from(groups) != 0 {
        return Err(bad);
    }
    let hg = real_heads / i64::from(groups);
    if hg <= 0 || CORE_HEADS % hg != 0 {
        return Err(bad);
    }
    let core_groups = CORE_HEADS / hg;
    let hg_hd = hg.checked_mul(hd).ok_or(bad)?;
    let stride0 = total.checked_mul(hg_hd).ok_or(bad)?;
    let offset = row0
        .checked_mul(hg_hd)
        .and_then(|x| x.checked_mul(2))
        .ok_or(bad)?;
    if row0 + rows > total {
        return Err(bad);
    }
    let src = TensorMeta {
        role: "L.pf.o32".to_owned(),
        dt: Dt::Bf16,
        shape: vec![core_groups, rows, hg_hd],
        stride: vec![stride0, hg_hd, 1],
        offset,
    };
    let dst = TensorMeta {
        role: "L.o".to_owned(),
        dt: Dt::Bf16,
        shape: vec![i64::from(groups), rows, hg_hd],
        stride: vec![stride0, hg_hd, 1],
        offset,
    };
    Ok(HeadCallMeta {
        name: OUT_GLUE,
        src,
        dst,
    })
}

/// A raw output-extraction call from explicit source/destination metadata
/// (`prefill_heads.zig:33 extract(e, source, dest)`).
#[must_use]
pub fn extract_call(src: TensorMeta, dst: TensorMeta) -> HeadCallMeta {
    HeadCallMeta {
        name: OUT_GLUE,
        src,
        dst,
    }
}

/// Validates [`HeadCallMeta`] through the ported `prefill_heads::glue_plan`
/// (`prefill_heads.zig:38`).
///
/// # Errors
/// [`Error::BadGlue`] for a malformed argument pair, unsupported head
/// ratio/count, or an unknown glue name.
pub fn plan_meta(c: &HeadCallMeta) -> Result<GluePlan, Error> {
    let src = Tensor {
        role: Role::Buf(&c.src.role),
        dt: c.src.dt,
        shape: &c.src.shape,
        stride: &c.src.stride,
        offset: c.src.offset,
    };
    let dst = Tensor {
        role: Role::Buf(&c.dst.role),
        dt: c.dst.dt,
        shape: &c.dst.shape,
        stride: &c.dst.stride,
        offset: c.dst.offset,
    };
    prefill_heads::glue_plan(c.name, &src, &dst)?.ok_or(Error::BadGlue)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::block::Options;
    use crate::block_admission;
    use crate::block_emit_host;
    use crate::block_prefill::{self, Part, Span};
    use crate::config::Config;

    fn bytes(t: &TensorMeta) -> Option<u64> {
        let mut elements: i64 = 1;
        for &d in &t.shape {
            elements = elements.checked_mul(d)?;
        }
        let elem = match t.dt {
            Dt::Bf16 | Dt::F16 | Dt::I16 => 2,
            Dt::F32 | Dt::I32 => 4,
            Dt::F64 | Dt::I64 => 8,
            Dt::I8 | Dt::U8 | Dt::Bool => 1,
        };
        u64::try_from(elements).ok()?.checked_mul(elem)
    }

    /// Mirrors `prefill_heads_test.zig:26` "prefill heads: world four emits
    /// and plans the padded 32-head operation" at the host metadata/copy-plan
    /// level (`prefill_heads.zig:21`-`:35`, `block_prefill_attn.zig:322`):
    /// four ranks of 16 heads / two groups, q32 `[17, 16384]` bf16 = 557,056
    /// bytes, sink32 `[32]` f32 = 128 bytes, out `[4, 17, 4096]` bf16 =
    /// 557,056 bytes, fused `H=32`, `BMQ=32`, `HG=8`, grid `[17, 1, 1]`.
    #[test]
    fn world_four_padded_head_metadata_matches_the_prefill_heads_walk() {
        let cfg = Config::default();
        assert_eq!(block_admission::native_prefill(&cfg, 4), Ok(()));
        for rank in 0..4u32 {
            let o = Options {
                world: 4,
                rank,
                ..Options::default()
            };
            let real_heads = block_emit_host::rank_heads(&cfg, &o).unwrap();
            let groups = block_emit_host::rank_groups(&cfg, &o).unwrap();
            assert_eq!((real_heads, groups), (16, 2));
            assert!(prefill_heads::padded(i64::from(real_heads)));
            let hg = i64::from(real_heads) / i64::from(groups);
            assert_eq!(hg, 8);
            let h = CORE_HEADS;
            assert_eq!(h, 32);
            let bmq = block_prefill::BMQ;
            assert_eq!(bmq, 32);
            let grid = [17, h / bmq, 1];
            assert_eq!(grid, [17, 1, 1]);

            let q = query_call(17, 512, i64::from(real_heads), "L.q", 0).unwrap();
            let qp = plan_meta(&q).unwrap();
            assert_eq!(q.src.shape, vec![17, 8192]);
            assert_eq!(q.dst.shape, vec![17, 16_384]);
            assert_eq!(q.dst.role, "L.pf.q32");
            assert_eq!(bytes(&q.dst), Some(557_056));
            assert_eq!((qp.width, qp.height), (16_384, 17));
            assert_eq!((qp.src_pitch, qp.dst_pitch), (16_384, 32_768));
            assert_eq!(qp.zero_bytes, 557_056);

            let s = sink_call(i64::from(real_heads), "L0.attn.sink", 0);
            let sp = plan_meta(&s).unwrap();
            assert_eq!(s.dst.role, "L.pf.sink32");
            assert_eq!(s.dst.shape, vec![32]);
            assert_eq!(bytes(&s.dst), Some(128));
            assert_eq!((sp.width, sp.height), (64, 1));
            assert_eq!((sp.src_pitch, sp.dst_pitch), (64, 128));
            assert_eq!(sp.zero_bytes, 128);

            let out = extract_views(groups, i64::from(real_heads), 17, 17, 512, 0).unwrap();
            let op = plan_meta(&out).unwrap();
            assert_eq!(out.src.shape, vec![4, 17, 4096]);
            assert_eq!(out.dst.shape, vec![2, 17, 4096]);
            assert_eq!(bytes(&out.src), Some(557_056));
            assert_eq!(bytes(&out.dst), Some(278_528));
            assert_eq!((op.width, op.height), (139_264, 2));
            assert_eq!((op.src_pitch, op.dst_pitch), (139_264, 139_264));
            assert_eq!(op.zero_bytes, 0);
        }
    }

    /// Mirrors `prefill_heads_test.zig:63` "prefill heads: several segments
    /// preserve row0 and group strides before the output projection" at the
    /// host metadata level: two spans 33 + 17 give total 50 with row0 0/33,
    /// query q32 `[50, 16384]` after `_rope`, fused out `[4, rows, 4096]`
    /// stride `[50*4096, 4096, 1]` offset `row0*4096*2`, Q offset four times
    /// that, and two `glue.pf_heads_out` copies preserving shape/stride/offset.
    #[test]
    fn multi_segment_padded_head_metadata_preserves_row0_and_group_strides() {
        let o = Options::default();
        let spans = [
            Span {
                slot: 0,
                start: 0,
                n: 33,
                row0: 0,
                cnt0: 0,
            },
            Span {
                slot: 1,
                start: 128,
                n: 17,
                row0: 0,
                cnt0: 0,
            },
        ];
        let (normalized, total) = block_prefill::plan_spans(&o, &spans, Part::Whole).unwrap();
        assert_eq!(total, 50);
        assert_eq!(normalized[0].row0, 0);
        assert_eq!(normalized[1].row0, 33);
        // world 4 rank 0: 16 real heads, 2 groups; padded to 32
        let real_heads = 16i64;
        let groups = 2u32;
        let q = query_call(50, 512, real_heads, "L.q", 0).unwrap();
        let qp = plan_meta(&q).unwrap();
        assert_eq!(q.src.shape, vec![50, 8192]);
        assert_eq!(q.dst.shape, vec![50, 16_384]);
        assert_eq!(prefill_heads::query_meta(50, 512).shape, [50, 16_384]);
        assert_eq!((qp.width, qp.height), (16_384, 50));
        assert_eq!(qp.zero_bytes, 50 * 32_768);
        for (j, sp) in normalized.iter().enumerate() {
            let rows = sp.n;
            let row0 = sp.row0;
            let out = extract_views(groups, real_heads, rows, total, 512, row0).unwrap();
            let op = plan_meta(&out).unwrap();
            let want_offset = row0 * 4096 * 2;
            assert_eq!(out.src.shape, vec![4, rows, 4096]);
            assert_eq!(out.dst.shape, vec![2, rows, 4096]);
            assert_eq!(out.src.stride, vec![50 * 4096, 4096, 1]);
            assert_eq!(out.dst.stride, out.src.stride);
            assert_eq!(out.src.offset, want_offset);
            assert_eq!(out.dst.offset, want_offset);
            // Q view offset in `_fused` is row0 * H * hd * 2 (H = 32), four
            // times the out view's row0 * hg * hd * 2 (hg * hd = 4096)
            assert_eq!(row0 * 32 * 512 * 2, want_offset * 4);
            assert_eq!((op.width, op.height), (2 * rows as usize * 4096, 2));
            assert_eq!((op.src_pitch, op.dst_pitch), (2 * 50 * 4096, 2 * 50 * 4096));
            assert_eq!(op.zero_bytes, 0);
            if j == 0 {
                assert_eq!(out.src.offset, 0);
            } else {
                assert_eq!(out.src.offset, 33 * 4096 * 2);
            }
        }
        // the number of output copies is core groups (4) / real groups (2) = 2
        let first = extract_views(groups, real_heads, normalized[0].n, total, 512, 0).unwrap();
        assert_eq!(first.src.shape[0] / first.dst.shape[0], 2);
    }

    /// Mirrors `world3_emit_test.zig:86` "world three: every rank's prefill
    /// pads its heads to the 32-head core and copies out its own groups"
    /// (`:3`-`:14` heads/groups tables, `:89`-`:105` copy shapes): ranks
    /// 24/24/16 heads in 3/3/2 groups all pad to the 32-head core, q32 and
    /// out stay `[n, 16384]`/`[4, n, 4096]`, and the per-rank real q / sink /
    /// destination copies keep the rank's own heads and groups.
    #[test]
    fn world_three_ranks_pad_their_own_heads_and_extract_their_own_groups() {
        let cfg = Config::default();
        let heads = [24i64, 24, 16];
        let groups = [3u32, 3, 2];
        for rank in 0..3usize {
            let o = Options {
                world: 3,
                rank: rank as u32,
                ..Options::default()
            };
            assert_eq!(
                block_emit_host::rank_heads(&cfg, &o),
                Ok(heads[rank] as u32)
            );
            assert_eq!(block_emit_host::rank_groups(&cfg, &o), Ok(groups[rank]));
            assert!(prefill_heads::padded(heads[rank]));
            let real_cols = heads[rank] * 512;
            let q = query_call(17, 512, heads[rank], "L.q", 0).unwrap();
            let qp = plan_meta(&q).unwrap();
            assert_eq!(q.src.shape, vec![17, real_cols]);
            assert_eq!(q.dst.shape, vec![17, 32 * 512]);
            assert!(qp.zero_bytes > 0);
            let s = sink_call(heads[rank], "L0.attn.sink", 0);
            let sp = plan_meta(&s).unwrap();
            assert_eq!(s.src.shape, vec![heads[rank]]);
            assert_eq!(s.dst.shape, vec![32]);
            assert_eq!(sp.zero_bytes, 128);
            let out = extract_views(groups[rank], heads[rank], 17, 17, 512, 0).unwrap();
            let op = plan_meta(&out).unwrap();
            assert_eq!(out.src.shape, vec![4, 17, 4096]);
            assert_eq!(out.dst.shape, vec![i64::from(groups[rank]), 17, 4096]);
            assert!(prefill_heads::part(out.dst.shape[0], out.src.shape[0]));
            assert_eq!(op.height as u32, groups[rank]);
            assert_eq!(op.zero_bytes, 0);
        }
    }

    /// Port-added: `glue_plan` refusals through [`plan_meta`] and
    /// [`extract_views`] (`prefill_heads.zig:43`-`:75`): non-half/three-quarter
    /// ratios, non-padded sink, bad strides/groups, and the core group tiling
    /// refusal (`block_prefill_attn.zig:301`).
    #[test]
    fn head_call_metadata_refuses_bad_ratios_and_strides() {
        // 20 of 32 is neither half nor three quarters
        let q = query_call(4, 512, 20, "L.q", 0).unwrap();
        assert_eq!(plan_meta(&q), Err(Error::BadGlue));
        // sink must be 16 or 24 real heads
        let s = sink_call(20, "L0.attn.sink", 0);
        assert_eq!(plan_meta(&s), Err(Error::BadGlue));
        // groups 1 of 4 is refused by part(dst, src)
        let out = extract_views(1, 8, 17, 17, 512, 0).unwrap();
        assert_eq!(plan_meta(&out), Err(Error::BadGlue));
        // malformed stride in an explicit extract call
        let bad_stride = HeadCallMeta {
            name: OUT_GLUE,
            src: TensorMeta {
                role: "L.pf.o32".to_owned(),
                dt: Dt::Bf16,
                shape: vec![4, 2, 8],
                stride: vec![16, 8, 2],
                offset: 0,
            },
            dst: TensorMeta {
                role: "L.o".to_owned(),
                dt: Dt::Bf16,
                shape: vec![2, 2, 8],
                stride: vec![16, 8, 1],
                offset: 0,
            },
        };
        assert_eq!(plan_meta(&bad_stride), Err(Error::BadGlue));
        // a different dtype between source and destination is refused
        let good = extract_views(2, 16, 17, 17, 512, 0).unwrap();
        let mut dt_mismatch = good;
        dt_mismatch.dst.dt = Dt::F32;
        assert_eq!(plan_meta(&dt_mismatch), Err(Error::BadGlue));
        // explicit raw call builder keeps the glue name
        let raw = extract_call(dt_mismatch.src, dt_mismatch.dst);
        assert_eq!(raw.name, "glue.pf_heads_out");
        // 24 heads in 4 groups: 6 a group, 32 is not a multiple of 6
        assert_eq!(extract_views(4, 24, 17, 17, 512, 0), Err(Error::BadGlue));
        // groups must divide real heads
        assert_eq!(extract_views(5, 16, 17, 17, 512, 0), Err(Error::BadGlue));
        // row0 + rows past total
        assert_eq!(extract_views(2, 16, 17, 17, 512, 1), Err(Error::BadGlue));
        // non-positive rows/heads
        assert_eq!(extract_views(2, 16, 0, 17, 512, 0), Err(Error::BadGlue));
        assert_eq!(extract_views(0, 16, 17, 17, 512, 0), Err(Error::BadGlue));
    }
}
