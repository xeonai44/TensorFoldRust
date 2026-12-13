//! Kimi K3's Metal pipelines and how each is dispatched; argument structs
//! mirror zig/kernels/metal/kimi.
//!
//! Port of `zig/src/families/kimi_k3/kernels.zig` (335 lines) — the
//! pipeline set and the launches. macOS-gated. The upstream kernels live
//! in kernels/metal/kimi/{dense,dense_mma,norms,experts,kda,mla,synth}.metal,
//! one metallib; the port compiles the same sources.

#![cfg(target_os = "macos")]

use tensorfold_metal::library::Library;
use tensorfold_metal::{Buffer, Device, Encoder, Pipeline};

use crate::store::Ref;

/// w_stride 0 means K (whole rows); a row-split shard sets the full row
/// length (upstream kernels.zig:16  RowsArgs).
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct RowsArgs {
    pub k: u32,
    pub n: u32,
    pub rows: u32,
    pub x_stride: u32,
    pub y_stride: u32,
    pub w_stride: u32,
    pub ls: u32,
    pub slice0: u32,
    pub beta: f32,
    pub lin: f32,
}

impl Default for RowsArgs {
    fn default() -> Self {
        RowsArgs {
            k: 0,
            n: 0,
            rows: 0,
            x_stride: 0,
            y_stride: 0,
            w_stride: 0,
            ls: 8,
            slice0: 0,
            beta: 0.0,
            lin: 0.0,
        }
    }
}

/// The attention residual's record (upstream kernels.zig:17  ResArgs).
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct ResArgs {
    pub d: u32,
    pub rows: u32,
    pub blocks: u32,
    pub flags: u32,
    pub eps: f32,
}

/// The rms norm's record (upstream kernels.zig:18  NormArgs).
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct NormArgs {
    pub d: u32,
    pub x_stride: u32,
    pub y_stride: u32,
    pub eps: f32,
}

/// The router's record (upstream kernels.zig:19  RouteArgs).
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct RouteArgs {
    pub experts: u32,
    pub topk: u32,
}

/// The expert plan's record (upstream kernels.zig:20  PlanArgs).
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct PlanArgs {
    pub pairs: u32,
    pub experts: u32,
    pub first: u32,
    pub last: u32,
}

/// The expert walks' record (upstream kernels.zig:21  XpArgs).
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct XpArgs {
    pub k: u32,
    pub n: u32,
    pub topk: u32,
    pub rows_max: u32,
    pub beta: f32,
    pub lin: f32,
}

/// The KDA walk's record (upstream kernels.zig:22  KdaArgs).
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct KdaArgs {
    pub heads: u32,
    pub head0: u32,
    pub proj_stride: u32,
    pub gate_stride: u32,
    pub out_stride: u32,
    pub log_rows: u32,
    pub lower_bound: f32,
    pub eps: f32,
}

/// The KDA record's alias in round.rs's reads (upstream names it KdaSeg).
pub type KdaRow = KdaSeg;

/// A KDA segment (upstream kernels.zig:23  KdaSeg).
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct KdaSeg {
    pub first: u32,
    pub rows: u32,
    pub kept: u32,
    pub flags: u32,
    pub slot: u32,
}

/// The KDA state's cache pointers (upstream kernels.zig:24  KdaState).
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct KdaState {
    pub s: u64,
    pub conv: u64,
    pub log_a: u64,
    pub log_k: u64,
    pub log_u: u64,
    pub log_x: u64,
}

/// The KDA weights' pointers (upstream kernels.zig:25  KdaWeights).
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct KdaWeights {
    pub conv_q: u64,
    pub conv_k: u64,
    pub conv_v: u64,
    pub a_log: u64,
    pub dt_bias: u64,
    pub o_norm: u64,
}

/// An MLA row's cache slot (upstream kernels.zig:26  MlaRow).
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct MlaRow {
    pub slot: u32,
    pub pos: u32,
}

/// The MLA walk's record (upstream kernels.zig:27  MlaArgs).
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct MlaArgs {
    pub cache: u64,
    pub slot_keys: u32,
    pub heads: u32,
    pub head0: u32,
    pub rows: u32,
    pub q_stride: u32,
    pub kv_stride: u32,
    pub gate_stride: u32,
    pub out_stride: u32,
    pub eps: f32,
    pub scale: f32,
}

/// The synthetic fill's record (upstream kernels.zig:28  FillArgs).
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct FillArgs {
    pub seed: u32,
    pub count: u32,
    pub kind: u32,
    pub e0: u32,
}

/// The routed experts' GPU pointers (upstream kernels.zig:29  ExpertPtrs).
#[derive(Clone, Copy, Debug, Default)]
#[repr(C)]
pub struct ExpertPtrs {
    pub w1p: u64,
    pub w1s: u64,
    pub w3p: u64,
    pub w3s: u64,
    pub w2p: u64,
    pub w2s: u64,
}

pub const RES_DELTA: u32 = 1;
pub const RES_PREFIX: u32 = 2;
pub const RES_APPEND: u32 = 4;
pub const SEG_COMMIT: u32 = 1;
pub const MLA_SPLITS: u32 = 16;
pub const FILL_W: u32 = 0;
pub const FILL_ONE: u32 = 1;
pub const FILL_U8: u32 = 2;
pub const FILL_E8: u32 = 3;

/// Rows a pass of the scalar row kernels; from `mma_rows` rows the MMA
/// kernels give the same bits faster (upstream kernels.zig:36).
const ROW_BLOCKS: [u32; 4] = [1, 2, 4, 8];
pub const MMA_ROWS: u32 = 16;

/// Floats in the MMA path's slice scratch for `rows` rows (upstream
/// kernels.zig:41  partFloats).
pub fn part_floats(rows: u32) -> usize {
    8 * rows.div_ceil(32) as usize * 32 * 16384
}

fn row_block(rows: u32) -> usize {
    for (i, &rb) in ROW_BLOCKS.iter().enumerate() {
        if rows <= rb {
            return i;
        }
    }
    ROW_BLOCKS.len() - 1
}

/// The fill's dtype (upstream's inline enum in fill).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FillDType {
    Bf16,
    F32,
    U8,
}

/// The pipelines (upstream kernels.zig:48  Kernels). The field names are
/// the kernels' names minus the k3_ prefix; the row/xp arrays index the
/// row-block and row-pass tables.
pub struct Kernels {
    rows_bf16: [Pipeline; 4],
    rows_f32: [Pipeline; 4],
    glus: [Pipeline; 4],
    slice_mma: Pipeline,
    slice_out_bf16: Pipeline,
    slice_out_f32: Pipeline,
    interleave: Pipeline,
    res_norm: Pipeline,
    rms_norm: Pipeline,
    add2: Pipeline,
    embed: Pipeline,
    router: Pipeline,
    argmax: Pipeline,
    route_plan: Pipeline,
    xp_up: [Pipeline; 2],
    xp_down: [Pipeline; 2],
    xp_combine: Pipeline,
    xp_combine_f32: Pipeline,
    kda: Pipeline,
    mla_cache: Pipeline,
    mla_qlat: Pipeline,
    mla_attend: Pipeline,
    mla_merge: Pipeline,
    mla_uv: Pipeline,
    fill_bf16: Pipeline,
    fill_f32: Pipeline,
    fill_u8: Pipeline,
    fp4_dequant: Pipeline,
    /// the timing peak's kernel (the family's cost harness reads it)
    #[allow(dead_code)] // upstream holds it for mma_costs' measurement
    mma_peak: Pipeline,
}

/// The single-pipeline fields (upstream's comptime field walk).
const SINGLE_FIELDS: [&str; 19] = [
    "slice_mma",
    "slice_out_bf16",
    "slice_out_f32",
    "interleave",
    "res_norm",
    "rms_norm",
    "add2",
    "embed",
    "router",
    "argmax",
    "route_plan",
    "xp_combine",
    "xp_combine_f32",
    "kda",
    "mla_cache",
    "mla_qlat",
    "mla_attend",
    "mla_merge",
    "mla_uv",
];

/// The remaining single fields (fills, the dequant and the peak).
const SINGLE_FIELDS_TAIL: [&str; 5] =
    ["fill_bf16", "fill_f32", "fill_u8", "fp4_dequant", "mma_peak"];

impl Kernels {
    pub fn init(device: &Device, lib: &Library) -> Result<Kernels, String> {
        let single = |name: &str| -> Result<Pipeline, String> {
            lib.pipeline(device, &format!("k3_{name}"), false)
        };
        let mut names = SINGLE_FIELDS.to_vec();
        names.extend_from_slice(&SINGLE_FIELDS_TAIL);
        let mut singles = Vec::with_capacity(names.len());
        for name in &names {
            singles.push(single(name)?);
        }
        let get = |name: &str| -> &Pipeline {
            &singles[names.iter().position(|n| *n == name).unwrap()]
        };
        let mut rows_bf16: Vec<Pipeline> = Vec::with_capacity(4);
        let mut rows_f32: Vec<Pipeline> = Vec::with_capacity(4);
        let mut glus: Vec<Pipeline> = Vec::with_capacity(4);
        for rb in ROW_BLOCKS {
            rows_bf16.push(single(&format!("rows_bf16_r{rb}"))?);
            rows_f32.push(single(&format!("rows_f32_r{rb}"))?);
            glus.push(single(&format!("glu_r{rb}"))?);
        }
        let mut xp_up: Vec<Pipeline> = Vec::with_capacity(2);
        let mut xp_down: Vec<Pipeline> = Vec::with_capacity(2);
        for rp in [1u32, 4] {
            xp_up.push(single(&format!("xp_up_r{rp}"))?);
            xp_down.push(single(&format!("xp_down_r{rp}"))?);
        }
        Ok(Kernels {
            rows_bf16: match <[Pipeline; 4]>::try_from(rows_bf16) {
            Ok(a) => a,
            Err(_) => unreachable!("four row blocks"),
        },
            rows_f32: match <[Pipeline; 4]>::try_from(rows_f32) {
            Ok(a) => a,
            Err(_) => unreachable!("four row blocks"),
        },
            glus: match <[Pipeline; 4]>::try_from(glus) {
            Ok(a) => a,
            Err(_) => unreachable!("four row blocks"),
        },
            slice_mma: get("slice_mma").clone(),
            slice_out_bf16: get("slice_out_bf16").clone(),
            slice_out_f32: get("slice_out_f32").clone(),
            interleave: get("interleave").clone(),
            res_norm: get("res_norm").clone(),
            rms_norm: get("rms_norm").clone(),
            add2: get("add2").clone(),
            embed: get("embed").clone(),
            router: get("router").clone(),
            argmax: get("argmax").clone(),
            route_plan: get("route_plan").clone(),
            xp_up: match <[Pipeline; 2]>::try_from(xp_up) {
            Ok(a) => a,
            Err(_) => unreachable!("two row passes"),
        },
            xp_down: match <[Pipeline; 2]>::try_from(xp_down) {
            Ok(a) => a,
            Err(_) => unreachable!("two row passes"),
        },
            xp_combine: get("xp_combine").clone(),
            xp_combine_f32: get("xp_combine_f32").clone(),
            kda: get("kda").clone(),
            mla_cache: get("mla_cache").clone(),
            mla_qlat: get("mla_qlat").clone(),
            mla_attend: get("mla_attend").clone(),
            mla_merge: get("mla_merge").clone(),
            mla_uv: get("mla_uv").clone(),
            fill_bf16: get("fill_bf16").clone(),
            fill_f32: get("fill_f32").clone(),
            fill_u8: get("fill_u8").clone(),
            fp4_dequant: get("fp4_dequant").clone(),
            mma_peak: get("mma_peak").clone(),
        })
    }

    /// y[r, n] = x`[r]` . w`[n]` for rows r (bf16 rounded, or fp32 when
    /// `f32_out`); `w` slice-interleaved, `part` scratch (upstream
    /// kernels.zig:114  rows).
    #[allow(clippy::too_many_arguments)]
    pub fn rows(
        &self,
        e: &Encoder<'_>,
        x: &Ref,
        w: &Ref,
        y: &Ref,
        part: &Ref,
        f32_out: bool,
        args: &RowsArgs,
    ) {
        self.rows_by(e, x, w, y, part, f32_out, args, args.rows >= MMA_ROWS);
    }

    /// `rows` on the kernel chosen by `mma` (both give the same bits);
    /// shapes the MMA path cannot tile stay scalar (upstream kernels.zig
    /// :119  rowsBy).
    #[allow(clippy::too_many_arguments)]
    pub fn rows_by(
        &self,
        e: &Encoder<'_>,
        x: &Ref,
        w: &Ref,
        y: &Ref,
        part: &Ref,
        f32_out: bool,
        args: &RowsArgs,
        mma: bool,
    ) {
        let mut a = *args;
        if a.w_stride == 0 {
            a.w_stride = a.k;
        }
        if mma && a.k % 256 == 0 && a.n % 64 == 0 {
            return self.sliced(e, x, w, None, y, part, f32_out, &a);
        }
        bind(e, &[x, w, y]);
        e.set_pipeline(if f32_out {
            &self.rows_f32[row_block(a.rows)]
        } else {
            &self.rows_bf16[row_block(a.rows)]
        });
        e.set_value(&a, 3);
        e.dispatch_groups((a.n.div_ceil(16) as u64, 1, 1), (128, 1, 1));
    }

    /// act[r, n] = situ(bf16(x . g`[n]`), bf16(x . u`[n]`)), bf16; `g` and `u`
    /// slice-interleaved, `part` scratch (upstream kernels.zig:130  glu).
    #[allow(clippy::too_many_arguments)]
    pub fn glu(&self, e: &Encoder<'_>, x: &Ref, g: &Ref, u: &Ref, y: &Ref, part: &Ref, args: &RowsArgs) {
        self.glu_by(e, x, g, u, y, part, args, args.rows >= MMA_ROWS);
    }

    /// `glu` on the kernel chosen by `mma` (both give the same bits)
    /// (upstream kernels.zig:135  gluBy).
    #[allow(clippy::too_many_arguments)]
    pub fn glu_by(
        &self,
        e: &Encoder<'_>,
        x: &Ref,
        g: &Ref,
        u: &Ref,
        y: &Ref,
        part: &Ref,
        args: &RowsArgs,
        mma: bool,
    ) {
        let mut a = *args;
        if a.w_stride == 0 {
            a.w_stride = a.k;
        }
        if mma && a.k % 256 == 0 && a.n % 32 == 0 {
            return self.sliced(e, x, g, Some(u), y, part, false, &a);
        }
        bind(e, &[x, g, u, y]);
        e.set_value(&a, 4);
        e.set_pipeline(&self.glus[row_block(a.rows)]);
        e.dispatch_groups((a.n.div_ceil(16) as u64, 1, 1), (128, 1, 1));
    }

    /// Slices [slice0, slice0 + n) of a row-split projection as fp32
    /// partials P`[s]``[r]``[n]` (a rank's share of the canon) (upstream
    /// kernels.zig:146  slicePartials).
    #[allow(clippy::too_many_arguments)]
    pub fn slice_partials(
        &self,
        e: &Encoder<'_>,
        x: &Ref,
        w: &Ref,
        part: &Ref,
        args: &RowsArgs,
        slice0: u32,
        n: u32,
    ) {
        let mut a = *args;
        if a.w_stride == 0 {
            a.w_stride = a.k;
        }
        a.slice0 = slice0;
        let zero = 0u32;
        e.set_pipeline(&self.slice_mma);
        bind(e, &[x, w, w, part]);
        e.set_value(&a, 4);
        e.set_value(&zero, 5);
        e.dispatch_groups(
            (n as u64, (a.n / 64) as u64, a.rows.div_ceil(32) as u64),
            (128, 1, 1),
        );
    }

    /// The MMA path in output chunks that fit `part` (8 slices x rows x
    /// 16384 floats): slice chains, then their tree (upstream kernels.zig
    /// :160  sliced).
    #[allow(clippy::too_many_arguments)]
    fn sliced(
        &self,
        e: &Encoder<'_>,
        x: &Ref,
        w0: &Ref,
        w1: Option<&Ref>,
        y: &Ref,
        part: &Ref,
        f32_out: bool,
        args: &RowsArgs,
    ) {
        let glu_on = (w1.is_some()) as u32;
        let chunk: u32 = if w1.is_some() { 8192 } else { 16384 };
        let tile: u32 = if w1.is_some() { 32 } else { 64 };
        let ysize: usize = if f32_out { 4 } else { 2 };
        let mut c0: u32 = 0;
        while c0 < args.n {
            let mut a = *args;
            a.n = chunk.min(args.n - c0);
            let woff = c0 as usize * a.w_stride as usize * 2;
            e.set_pipeline(&self.slice_mma);
            bind(e, &[x, &w0.at(woff), &(w1.unwrap_or(w0)).at(woff), part]);
            e.set_value(&a, 4);
            e.set_value(&glu_on, 5);
            e.dispatch_groups(
                (8, (a.n / tile) as u64, a.rows.div_ceil(32) as u64),
                (128, 1, 1),
            );
            e.set_pipeline(if f32_out {
                &self.slice_out_f32
            } else {
                &self.slice_out_bf16
            });
            bind(e, &[part, &y.at(c0 as usize * ysize)]);
            e.set_value(&a, 2);
            e.set_value(&glu_on, 3);
            e.dispatch((a.n as u64, a.rows as u64, 1), (64, 4, 1));
            c0 += chunk;
        }
    }

    /// dst = `src` [N, K] with row blocks interleaved by slice, the layout
    /// the row kernels read whole cache lines from (upstream kernels.zig
    /// :183  interleaved).
    pub fn interleaved(&self, e: &Encoder<'_>, src: &Ref, dst: &Ref, n: u32, k: u32) {
        e.set_pipeline(&self.interleave);
        bind(e, &[src, dst]);
        e.set_value(&[k, n], 2);
        e.dispatch((k as u64 / 8, n as u64, 1), (64, 1, 1));
    }

    /// Residual add, attention residual over the round's block entries,
    /// then a KimiRMSNorm: one row a threadgroup (upstream kernels.zig:191
    /// resNorm).
    #[allow(clippy::too_many_arguments)]
    pub fn res_norm(
        &self,
        e: &Encoder<'_>,
        p: &Ref,
        delta: &Ref,
        blocks: &Ref,
        w_norm: &Ref,
        w_proj: &Ref,
        w_out: &Ref,
        out: &Ref,
        a: &ResArgs,
    ) {
        e.set_pipeline(&self.res_norm);
        bind(e, &[p, delta, blocks, w_norm, w_proj, w_out, out]);
        e.set_value(a, 7);
        e.dispatch_groups((a.rows as u64, 1, 1), (256, 1, 1));
    }

    pub fn rms_norm(&self, e: &Encoder<'_>, x: &Ref, w: &Ref, y: &Ref, rows_n: u32, a: &NormArgs) {
        e.set_pipeline(&self.rms_norm);
        bind(e, &[x, w, y]);
        e.set_value(a, 3);
        e.dispatch_groups((rows_n as u64, 1, 1), (256, 1, 1));
    }

    /// out = bf16(a + b) over `count` values (a multiple of 4) (upstream
    /// kernels.zig:206  add).
    pub fn add(&self, e: &Encoder<'_>, a_ref: &Ref, b_ref: &Ref, out: &Ref, count: u32) {
        e.set_pipeline(&self.add2);
        bind(e, &[a_ref, b_ref, out]);
        e.set_value(&(count / 4), 3);
        e.dispatch((count as u64 / 4, 1, 1), (256, 1, 1));
    }

    pub fn embed_rows(&self, e: &Encoder<'_>, ids: &Ref, table: &Ref, out: &Ref, rows_n: u32, d: u32) {
        e.set_pipeline(&self.embed);
        bind(e, &[ids, table, out]);
        e.set_value(&d, 3);
        e.dispatch((d as u64 / 4, rows_n as u64, 1), (256, 1, 1));
    }

    #[allow(clippy::too_many_arguments)] // upstream route_topk's own shape
    pub fn route_topk(
        &self,
        e: &Encoder<'_>,
        logits: &Ref,
        bias: &Ref,
        ids: &Ref,
        weights: &Ref,
        rows_n: u32,
        a: &RouteArgs,
    ) {
        e.set_pipeline(&self.router);
        bind(e, &[logits, bias, ids, weights]);
        e.set_value(a, 4);
        e.dispatch_groups((rows_n as u64, 1, 1), (1024, 1, 1));
    }

    pub fn greedy(&self, e: &Encoder<'_>, logits: &Ref, out: &Ref, rows_n: u32, v: u32) {
        e.set_pipeline(&self.argmax);
        bind(e, &[logits, out]);
        e.set_value(&v, 2);
        e.dispatch_groups((rows_n as u64, 1, 1), (256, 1, 1));
    }

    /// Group a round's (row, rank) pairs by local expert; slots and pair
    /// positions stay on the GPU (upstream kernels.zig:222  plan).
    #[allow(clippy::too_many_arguments)]
    pub fn plan(
        &self,
        e: &Encoder<'_>,
        ids: &Ref,
        slots: &Ref,
        nslots: &Ref,
        pairs: &Ref,
        where_: &Ref,
        a: &PlanArgs,
    ) {
        e.set_pipeline(&self.route_plan);
        bind(e, &[ids, slots, nslots, pairs, where_]);
        e.set_value(a, 5);
        e.dispatch_groups((1, 1, 1), (1024, 1, 1));
    }

    /// Every slot's expert on its pairs: gate|up with SiTU (`down` false)
    /// or down; `max_slots` bounds the grid (upstream kernels.zig:230
    /// experts).
    #[allow(clippy::too_many_arguments)]
    pub fn experts(
        &self,
        e: &Encoder<'_>,
        down: bool,
        x: &Ref,
        table: &Ref,
        slots: &Ref,
        nslots: &Ref,
        pairs: &Ref,
        out: &Ref,
        many: bool,
        max_slots: u32,
        a: &XpArgs,
    ) {
        e.set_pipeline(if down {
            &self.xp_down[many as usize]
        } else {
            &self.xp_up[many as usize]
        });
        bind(e, &[x, table, slots, nslots, pairs, out]);
        e.set_value(a, 6);
        e.dispatch_groups(((a.n / 32) as u64, max_slots as u64, 1), (256, 1, 1));
    }

    /// The routed sum in the cluster's order: a node's aligned groups
    /// [group0, group0 + ngroups) as their subtree (upstream kernels.zig
    /// :238  combine).
    #[allow(clippy::too_many_arguments)]
    pub fn combine(
        &self,
        e: &Encoder<'_>,
        out: &Ref,
        where_: &Ref,
        weights: &Ref,
        y: &Ref,
        ids: &Ref,
        rows_n: u32,
        f32_out: bool,
        per_group: u32,
        group0: u32,
        ngroups: u32,
        a: &XpArgs,
    ) {
        e.set_pipeline(if f32_out {
            &self.xp_combine_f32
        } else {
            &self.xp_combine
        });
        bind(e, &[out, where_, weights, y, ids]);
        e.set_value(a, 5);
        e.set_value(&[per_group, group0, ngroups], 6);
        e.dispatch((a.n as u64, rows_n as u64, 1), (256, 1, 1));
    }

    /// KDA over a round: a threadgroup per (local head, segment), rows in
    /// order inside (upstream kernels.zig:246  kdaRound).
    #[allow(clippy::too_many_arguments)]
    pub fn kda_round(
        &self,
        e: &Encoder<'_>,
        proj: &Ref,
        f: &Ref,
        braw: &Ref,
        g2: &Ref,
        y: &Ref,
        segs: &Ref,
        nseg: u32,
        s: &KdaState,
        w: &KdaWeights,
        a: &KdaArgs,
    ) {
        e.set_pipeline(&self.kda);
        bind(e, &[proj, f, braw, g2, y, segs]);
        e.set_value(s, 6);
        e.set_value(w, 7);
        e.set_value(a, 8);
        e.dispatch_groups((a.heads as u64, nseg as u64, 1), (256, 1, 1));
    }

    pub fn mla_cache(&self, e: &Encoder<'_>, kv: &Ref, w: &Ref, rows_ref: &Ref, a: &MlaArgs) {
        e.set_pipeline(&self.mla_cache);
        bind(e, &[kv, w, rows_ref]);
        e.set_value(a, 3);
        e.dispatch_groups((a.rows as u64, 1, 1), (256, 1, 1));
    }

    pub fn mla_qlat(&self, e: &Encoder<'_>, q: &Ref, kvb: &Ref, qlat: &Ref, a: &MlaArgs) {
        e.set_pipeline(&self.mla_qlat);
        bind(e, &[q, kvb, qlat]);
        e.set_value(a, 3);
        e.dispatch_groups((2, a.heads as u64, 1), (256, 1, 1));
    }

    /// Up to 32 heads a threadgroup (a simdgroup a head) share each staged
    /// key tile: a TP-4 node reads a row's keys once (upstream kernels.zig
    /// :266  mlaAttend).
    pub fn mla_attend(&self, e: &Encoder<'_>, q: &Ref, qlat: &Ref, rows_ref: &Ref, partial: &Ref, a: &MlaArgs) {
        e.set_pipeline(&self.mla_attend);
        bind(e, &[q, qlat, rows_ref, partial]);
        e.set_value(a, 4);
        let fit = 32.min(self.mla_attend.max_threads() / 32) as u32;
        let groups = a.heads.div_ceil(fit);
        let per = a.heads.div_ceil(groups);
        e.dispatch_groups(
            (groups as u64, MLA_SPLITS as u64, a.rows as u64),
            ((32 * per) as u64, 1, 1),
        );
    }

    pub fn mla_merge(&self, e: &Encoder<'_>, partial: &Ref, rows_ref: &Ref, olat: &Ref, a: &MlaArgs) {
        e.set_pipeline(&self.mla_merge);
        bind(e, &[partial, rows_ref, olat]);
        e.set_value(a, 3);
        e.dispatch_groups((a.heads as u64, a.rows as u64, 1), (256, 1, 1));
    }

    pub fn mla_uv(&self, e: &Encoder<'_>, olat: &Ref, kvb: &Ref, gate: &Ref, y: &Ref, a: &MlaArgs) {
        e.set_pipeline(&self.mla_uv);
        bind(e, &[olat, kvb, gate, y]);
        e.set_value(a, 4);
        e.dispatch_groups(((128 / 4) as u64, a.heads as u64, 1), (128, 1, 1));
    }

    /// Synthetic values (test data): kind fill_w/fill_one into bf16 or
    /// f32, fill_u8/fill_e8 into bytes (upstream kernels.zig:286  fill).
    pub fn fill(&self, e: &Encoder<'_>, out: &Ref, dtype: FillDType, a: &FillArgs) {
        let p = match dtype {
            FillDType::Bf16 => &self.fill_bf16,
            FillDType::F32 => &self.fill_f32,
            FillDType::U8 => &self.fill_u8,
        };
        e.set_pipeline(p);
        e.set_buffer(&out.buf, out.off, 0);
        e.set_value(a, 1);
        e.dispatch((a.count as u64, 1, 1), (256, 1, 1));
    }

    pub fn dequant(&self, e: &Encoder<'_>, packed_ref: &Ref, scales: &Ref, out: &Ref, n: u32, k: u32) {
        e.set_pipeline(&self.fp4_dequant);
        bind(e, &[packed_ref, scales, out]);
        e.set_value(&k, 3);
        e.dispatch((k as u64 / 2, n as u64, 1), (256, 1, 1));
    }
}

fn bind(e: &Encoder<'_>, refs: &[&Ref]) {
    for (i, r) in refs.iter().enumerate() {
        e.set_buffer(&r.buf, r.off, i);
    }
}

/// A buffer's GPU address plus a byte offset, for the argument structs
/// that carry pointers (upstream kernels.zig:333  addr).
pub fn addr(r: &Ref) -> u64 {
    r.buf.gpu_address() + r.off as u64
}

#[allow(unused)]
fn _witness(_: &Buffer) {}
