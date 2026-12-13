//! Prompt chunks of up to PMAX rows: projections on the 6-bit tensor-unit
//! kernels, experts sorted by expert and gathered, the decode's row kernels
//! at the chunk's rows, and DeltaNet storing only its last row's state.
//!
//! Port of `zig/src/families/flashnext/replay.zig`'s Prompt half (lines
//! 2410-3388) — its own module for reviewability. The staggered segments
//! run through the port's `core::segments` runner (the Hooks); speed-up
//! mode's pair chunk and the MTP pair exchange are Phase 3 with the fabric.

#![cfg(target_os = "macos")]

use std::rc::Rc;

use tensorfold_core::frags;
use tensorfold_core::segments::{Lane, SegWait, SegmentsHooks, SEGMENTS_MAX};
use tensorfold_metal::library::{CompileOptions, Library};
use tensorfold_metal::{Encoder, Pipeline, Queue};

use crate::marks::MARKS;
use crate::replay::{buf_i32, variant_text, Buf, Error, Model, Result, Run, CAP, D, GROUPS, LAYERS, PLE_TAIL, WIDE};

/// Rows a chunk (upstream replay.zig:2409  PMAX).
pub const PMAX: usize = 8192;

/// The prompt's own buffers for chunks of up to PMAX rows (each staggered
/// segment has its own set; upstream replay.zig:2467  buffers).
pub struct Buffers {
    pub ids: Buf,
    pub pids: Buf,
    pub h: [Buf; 2],
    pub ssp: Buf,
    pub normed: Buf,
    pub dn: Buf,
    pub hact: Buf,
    pub inj_a: Buf,
    pub inj_m: Buf,
    pub up: Buf,
    pub mixed: Buf,
    pub p: Buf,
    pub gout: Buf,
    pub branch: Buf,
    pub cso: Buf,
    pub q: Buf,
    pub kout: Buf,
    pub iq: Buf,
    pub po: Buf,
    pub pm: Buf,
    pub aout: Buf,
    pub pos: Buf,
    pub nk: Buf,
    pub zeros: Buf,
    pub kvmeta: Buf,
    pub lg: Buf,
    pub pick: Buf,
    pub wts: Buf,
    pub cnt: Buf,
    pub off: Buf,
    pub cur: Buf,
    pub row_of: Buf,
    pub xs: Buf,
    pub g: Buf,
    pub u: Buf,
    pub a: Buf,
    pub ds: Buf,
    pub sg: Buf,
    pub su: Buf,
    pub sa: Buf,
    pub ydown: Buf,
    pub emb: Buf,
    pub kvp: Buf,
    pub gated: Buf,
    pub hout: Buf,
    pub cin: Buf,
    pub rows: Buf,
    pub part: Buf,
    pub qn: Buf,
    pub kn: Buf,
    pub v: Buf,
    pub gg: Buf,
    pub beta: Buf,
    pub ys: Buf,
    pub mids: Buf,
    pub n_add: Buf,
}

fn of(r: &mut Run, n: usize) -> Result<Buf> {
    r.buffer(n)
}

/// The buffers (upstream replay.zig:2467  buffers — the R = PMAX layout).
pub fn buffers(r: &mut Run) -> Result<Buffers> {
    Ok(Buffers {
        ids: of(r, PMAX * 4)?,
        pids: of(r, PMAX * 16 * 4)?,
        h: [of(r, PMAX * WIDE * 2)?, of(r, PMAX * WIDE * 2)?],
        ssp: of(r, PMAX * 10 * 4 * 4)?,
        normed: of(r, PMAX * WIDE * 2)?,
        dn: of(r, PMAX * 324 * 2)?,
        hact: of(r, PMAX * 320 * 2)?,
        inj_a: of(r, PMAX * 4 * 2)?,
        inj_m: of(r, PMAX * 4 * 2)?,
        up: of(r, PMAX * WIDE * 2)?,
        mixed: of(r, PMAX * D * 2)?,
        p: of(r, PMAX * 16480 * 2)?,
        gout: of(r, PMAX * 6144 * 2)?,
        branch: of(r, PMAX * D * 2)?,
        cso: of(r, crate::replay::CS_ROW)?,
        q: of(r, PMAX * 24 * 256 * 2)?,
        kout: of(r, PMAX * 2 * 256 * 2)?,
        iq: of(r, PMAX * 4 * 128 * 2)?,
        po: of(r, 64)?,
        pm: of(r, 64)?,
        aout: of(r, PMAX * 6144 * 2)?,
        pos: of(r, PMAX * 4)?,
        nk: of(r, PMAX * 4)?,
        zeros: of(r, PMAX * 4)?,
        kvmeta: of(r, 16)?,
        lg: of(r, PMAX * 513 * 4)?,
        pick: of(r, PMAX * 10 * 4)?,
        wts: of(r, PMAX * 10 * 4)?,
        cnt: of(r, 512 * 4)?,
        off: of(r, 513 * 4)?,
        cur: of(r, 512 * 4)?,
        row_of: of(r, PMAX * 10 * 4)?,
        xs: of(r, PMAX * 10 * D * 2)?,
        g: of(r, PMAX * 10 * 640 * 2)?,
        u: of(r, PMAX * 10 * 640 * 2)?,
        a: of(r, PMAX * 10 * 640 * 2)?,
        ds: of(r, PMAX * 10 * D * 2)?,
        sg: of(r, PMAX * 640 * 2)?,
        su: of(r, PMAX * 640 * 2)?,
        sa: of(r, PMAX * 640 * 2)?,
        ydown: of(r, PMAX * 11 * D * 2)?,
        emb: of(r, PMAX * D * 2)?,
        kvp: of(r, PMAX * 12800 * 2)?,
        gated: of(r, PMAX * WIDE * 2)?,
        hout: of(r, PMAX * WIDE * 2)?,
        cin: of(r, (PLE_TAIL + PMAX) * WIDE * 2)?,
        rows: of(r, 16)?,
        part: of(r, 8 * PMAX * 324 * 4)?,
        qn: of(r, PMAX * 16 * 128 * 4)?,
        kn: of(r, PMAX * 16 * 128 * 4)?,
        v: of(r, PMAX * 48 * 128 * 4)?,
        gg: of(r, PMAX * 48 * 4)?,
        beta: of(r, PMAX * 48 * 4)?,
        ys: of(r, PMAX * 6144 * 4)?,
        mids: of(r, PMAX * 4)?,
        n_add: of(r, 16)?,
    })
}

impl Buffers {
    /// The size pin the layout rides (a chunk of PMAX rows).
    pub fn sizes_pin(&self) -> bool {
        self.ids.b.len() == PMAX * 4
            && self.pids.b.len() == PMAX * 16 * 4
            && self.h[0].b.len() == PMAX * WIDE * 2
            && self.p.b.len() == PMAX * 16480 * 2
            && self.ys.b.len() == PMAX * 6144 * 4
            && self.cin.b.len() == (PLE_TAIL + PMAX) * WIDE * 2
    }
}

/// One prompt (upstream replay.zig:2410  Prompt). A staggered segment's
/// `sibling` shares the compiled kernels and loaded weights, with its own
/// buffers, selection and queue.
pub struct Prompt {
    /// the runner the prompt serves on (upstream's `r: *Run`; the engine
    /// owns the Run and outlives every prompt it makes)
    pub(crate) run: *const Run,
    pub qmm6: Pipeline,
    pub gather64: Pipeline,
    pub gather32: Pipeline,
    pub qmm6_128: Pipeline,
    pub gather128: Pipeline,
    pub gu64: Pipeline,
    /// a later staggered segment's queue (made at first use)
    pub seg_queue: Option<Queue>,
    /// the last chunk's streams before the final mixer (each segment's own)
    pub last: Buf,
    pub gu32: Pipeline,
    /// the experts' gate and up products and activation in one pass (same bits)
    pub fused_gu: bool,
    /// expert tile rows (0: by the average rows an expert)
    pub expert_bm: usize,
    /// the MTP head's attention projection, fce, fch in MLX layout
    /// (pack_mtp_mlx.safetensors)
    pub mtp_w: Option<[[Buf; 3]; 3]>,
    /// 128-row tiles (a dequantized weight block serves twice the rows;
    /// the same bits)
    pub tall_tiles: bool,
    pub router_mm: Pipeline,
    pub attn256: Pipeline,
    pub splitk: Pipeline,
    pub parts_sum: Pipeline,
    /// normed, act, mix, router, route, offsets, sort, gather rows, act2,
    /// scatter, copy, DeltaNet pre/scan/post, scan4, scan8
    pub pl: [Pipeline; 16],
    /// scan4 with a state row over 16 lanes, 8 rows a simdgroup
    pub scan8: bool,
    /// the DeltaNet recurrence with four state rows a simdgroup and both
    /// reductions at once
    pub scan4: bool,
    /// the patched q4_gdn storing only the last row's state
    pub gdn: Rc<crate::replay::Variant>,
    pub gdn_grid: (u64, u64, u64),
    pub gdn_tg: (u64, u64, u64),
    /// long prompts: selection for the chunk's rows
    pub sel: Option<crate::replay::Select>,
    /// rows a chunk
    pub step: usize,
    /// prompt rows' scores and attention on the tensor units (false: the
    /// decode's kernels)
    pub fast_attn: bool,
    pub sattn: Pipeline,
    pub scores_nax: Pipeline,
    /// timing knock-outs: 1 experts, 2 DeltaNet, 4 attention, 8 projections,
    /// 16 hyper-connections, 32 routing, 64 router, 128 sort, 256 row moves,
    /// 512 shared expert, 1024 sparse attention
    pub skip: u32,
    pub proj: Vec<[Buf; 3]>,
    pub out: Vec<[Buf; 3]>,
    pub ple_kv: [Buf; 3],
    /// The prompt's weights at their widths (prompt_w.zig's Wide); none on a
    /// 6/32 checkpoint, which keeps every recorded launch.
    pub wide: Option<crate::prompt_w::Wide>,
    pub b: Buffers,
}

impl Prompt {
    /// The prompt over a loaded pack (upstream replay.zig:2427  init).
    pub fn init(r: &mut Run, dir: &str) -> Result<Prompt> {
        let header = r.xnew_header.clone();
        let device = r.device().clone();
        let alib = Library::from_source(
            &device,
            &frags::source(&device, crate::sources::ATTN),
            CompileOptions::mlx(),
        )?;
        let sattn = alib.pipeline(&device, "tf_sattn_nax", false)?;
        let scores_nax = alib.pipeline(&device, "tf_idx_scores_nax", false)?;
        let qlib = Library::from_source(
            &device,
            &frags::source(&device, &crate::sources::qmm6()),
            CompileOptions::mlx(),
        )?;
        let p = |name: &str| -> Result<Pipeline> { Ok(qlib.pipeline(&device, name, false)?) };
        frags::check(&r.gpu).map_err(|e| Error::GpuFailed(e.to_string()))?;
        let glib = Library::from_source(
            &device,
            &format!("{header}{}", crate::sources::PROMPT),
            CompileOptions::mlx(),
        )?;
        let g = |name: &str| -> Result<Pipeline> { Ok(glib.pipeline(&device, name, false)?) };
        let names = [
            "pf_hc_normed", "pf_hc_act", "pf_hc_mix", "pf_router", "pf_route", "pf_offsets",
            "pf_sort", "pf_gather_rows", "pf_act", "pf_scatter_y", "pf_copy", "pf_gdn_pre",
            "pf_gdn_scan", "pf_gdn_post", "pf_gdn_scan4", "pf_gdn_scan8",
        ];
        let mut pl: Vec<Pipeline> = Vec::with_capacity(16);
        for n in names {
            pl.push(g(n)?);
        }
        let pl: [Pipeline; 16] = match pl.try_into() {
            Ok(a) => a,
            Err(_) => return Err(Error::NoKernel),
        };
        // DeltaNet at the chunk's rows, storing only the last row's
        // recurrent state (in row 0)
        let gs = r
            .roles
            .get("q4_gdn@gdn|8")
            .ok_or_else(|| Error::NoSite("q4_gdn@gdn|8".into()))?
            .clone();
        let f = variant_text(&gs.v)?;
        let from = "SO[((size_t(r) * NV + hv)";
        if f.matches(from).count() != 1 {
            return Err(Error::GdnPatch);
        }
        let patched = f.replace(from, "if (r == R - 1) SO[((size_t(0) * NV + hv)");
        let dlib = Library::from_source(&device, &patched, CompileOptions::mlx())?;
        let gdn_pipe = dlib.pipeline(&device, &gs.v.name, false)?;
        let mut gdn = (*gs.v).clone();
        gdn.pipe = gdn_pipe;
        let gdn = Rc::new(gdn);
        r.index_file(&format!("{dir}/pack_mlx.safetensors"))?;
        let mut proj: Vec<[Buf; 3]> = Vec::with_capacity(LAYERS);
        let mut out: Vec<[Buf; 3]> = Vec::with_capacity(LAYERS);
        for i in 0..LAYERS {
            let kind = if i % 4 != 3 { "gdn" } else { "att" };
            let o_name = if i % 4 != 3 { "out" } else { "o" };
            let in_name = if i % 4 != 3 { "in" } else { "proj" };
            let mut pin: Vec<Buf> = Vec::with_capacity(3);
            let mut pout: Vec<Buf> = Vec::with_capacity(3);
            for suf in ["mw", "ms", "mb"] {
                pin.push(r.load(&format!("L{i}.{kind}.{in_name}.{suf}"))?);
                pout.push(r.load(&format!("L{i}.{kind}.{o_name}.{suf}"))?);
            }
            proj.push(pin.try_into().map_err(|_| Error::NoTensor("proj".into()))?);
            out.push(pout.try_into().map_err(|_| Error::NoTensor("out".into()))?);
        }
        let ple_kv = [
            r.load("ple.kv.mw")?,
            r.load("ple.kv.ms")?,
            r.load("ple.kv.mb")?,
        ];
        let mtp_w = match r.index_file(&format!("{dir}/pack_mtp_mlx.safetensors")) {
            Ok(()) => {
                let mut w: Vec<[Buf; 3]> = Vec::with_capacity(3);
                for name in ["mtp.att.proj", "mtp.fce", "mtp.fch"] {
                    let mut row: Vec<Buf> = Vec::with_capacity(3);
                    for suf in ["mw", "ms", "mb"] {
                        row.push(r.load(&format!("{name}.{suf}"))?);
                    }
                    w.push(row.try_into().map_err(|_| Error::NoTensor(name.into()))?);
                }
                Some(w.try_into().map_err(|_| Error::NoTensor("mtp_w".into()))?)
            }
            Err(_) => None,
        };
        let b = buffers(r)?;
        let sel = crate::replay::Select::init(r, PMAX)?;
        let last = b.h[0].clone();
        Ok(Prompt {
            run: r as *const Run,
            wide: None,
            qmm6: p("tf_qmm6_t_nax")?,
            gather64: p("tf_gather_qmm6_nax_64")?,
            gather32: p("tf_gather_qmm6_nax_32")?,
            qmm6_128: p("tf_qmm6_t_nax_128")?,
            gather128: p("tf_gather_qmm6_nax_128")?,
            gu64: p("tf_gather_gu6_nax_64")?,
            gu32: p("tf_gather_gu6_nax_32")?,
            seg_queue: None,
            last,
            fused_gu: true,
            expert_bm: 0,
            mtp_w,
            tall_tiles: false, // measured: no faster than 64-row tiles (same bits)
            router_mm: p("tf_mm_bf16_f32_t_nax")?,
            attn256: p("tf_attn256_nax")?,
            splitk: p("tf_qmm6_splitk_nax")?,
            parts_sum: p("tf_parts_sum")?,
            pl,
            scan8: true,
            scan4: true,
            gdn,
            gdn_grid: gs.grid,
            gdn_tg: gs.tg,
            sel,
            step: PMAX,
            fast_attn: true,
            sattn,
            scores_nax,
            skip: 0,
            proj,
            out,
            ple_kv,
            b,
        })
    }

    /// Another staggered segment's prompt: the same kernels and weights,
    /// its own buffers, selection and queue (upstream replay.zig:2496
    /// sibling).
    pub fn sibling(&self, r: &mut Run) -> Result<Prompt> {
        let b = buffers(r)?;
        let sel = crate::replay::Select::init(r, PMAX)?;
        let last = b.h[0].clone();
        Ok(Prompt {
            run: self.run,
            qmm6: self.qmm6.clone(),
            gather64: self.gather64.clone(),
            gather32: self.gather32.clone(),
            qmm6_128: self.qmm6_128.clone(),
            gather128: self.gather128.clone(),
            gu64: self.gu64.clone(),
            gu32: self.gu32.clone(),
            seg_queue: None,
            last,
            fused_gu: self.fused_gu,
            expert_bm: self.expert_bm,
            mtp_w: self.mtp_w.clone(),
            tall_tiles: self.tall_tiles,
            router_mm: self.router_mm.clone(),
            attn256: self.attn256.clone(),
            splitk: self.splitk.clone(),
            parts_sum: self.parts_sum.clone(),
            pl: self.pl.clone(),
            scan8: self.scan8,
            scan4: self.scan4,
            gdn: self.gdn.clone(),
            gdn_grid: self.gdn_grid,
            gdn_tg: self.gdn_tg,
            sel,
            step: self.step,
            fast_attn: self.fast_attn,
            sattn: self.sattn.clone(),
            scores_nax: self.scores_nax.clone(),
            skip: self.skip,
            proj: self.proj.clone(),
            out: self.out.clone(),
            ple_kv: self.ple_kv.clone(),
            wide: self.wide.clone(),
            b,
        })
    }

    /// The runner (the engine's own; see the `run` field's note).
    pub(crate) fn run(&self) -> &Run {
        // Safety: the engine owns the Run and outlives every prompt.
        unsafe { &*self.run }
    }

    fn bind(
        &self,
        enc: &Encoder<'_>,
        pipe: &Pipeline,
        bufs: &[&Buf],
    ) {
        enc.set_pipeline(pipe);
        for (j, b) in bufs.iter().enumerate() {
            enc.set_buffer(&b.b, b.off, j);
        }
    }

    /// y[rows, n] (row stride ldy, 0: n) = x[rows, k] W^T, W 6-bit g32 in
    /// MLX's layout (upstream replay.zig:2518  qmm).
    #[allow(clippy::too_many_arguments)] // upstream qmm's own shape
    pub fn qmm(
        &self,
        r: &Run,
        enc: &Encoder<'_>,
        x: &Buf,
        w: &[Buf; 3],
        k: usize,
        n: usize,
        rows: usize,
        y: &Buf,
        ldy: usize,
    ) {
        if self.skip & 8 != 0 {
            return;
        }
        let tall = self.tall_tiles && rows >= 512;
        self.bind(
            enc,
            if tall { &self.qmm6_128 } else { &self.qmm6 },
            &[&w[0], &w[1], &w[2], x],
        );
        let prm = [k as i32, n as i32, rows as i32, ldy as i32];
        enc.set_value(&prm, 4);
        enc.set_buffer(&y.b, y.off, 5);
        let bm: usize = if tall { 128 } else { 64 };
        enc.dispatch(
            ((n.div_ceil(64)) as u64 * 128, (rows.div_ceil(bm)) as u64, 1),
            (128, 1, 1),
        );
        if !r.serial {
            enc.barrier();
        }
    }

    /// y[pairs, n] = x`[slot]` W_e^T over the sorted slots, the experts'
    /// first slots in b.off (upstream replay.zig:2533  gather).
    #[allow(clippy::too_many_arguments)] // upstream gather's own shape
    pub fn gather(
        &self,
        r: &Run,
        enc: &Encoder<'_>,
        x: &Buf,
        w: &[Buf],
        k: usize,
        n: usize,
        pairs: usize,
        y: &Buf,
    ) {
        if self.skip & 1 != 0 {
            return;
        }
        // tiles of 32, 64 or 128 rows as experts average 32 and 128 rows
        // (128: FZ prompt chunks of thousands of rows)
        let bm: usize = if self.expert_bm != 0 {
            self.expert_bm
        } else if self.tall_tiles && pairs >= 512 * 128 {
            128
        } else if pairs >= 512 * 32 {
            64
        } else {
            32
        };
        self.bind(
            enc,
            if bm == 128 {
                &self.gather128
            } else if bm == 64 {
                &self.gather64
            } else {
                &self.gather32
            },
            &[x, &w[0], &w[1], &w[2], &self.b.off],
        );
        let prm = [pairs as i32, n as i32, k as i32, 512];
        enc.set_value(&prm, 5);
        enc.set_buffer(&y.b, y.off, 6);
        enc.dispatch(
            ((n.div_ceil(64)) as u64 * 128, (pairs / bm + 512) as u64, 1),
            (128, 1, 1),
        );
        if !r.serial {
            enc.barrier();
        }
    }

    /// a[pairs, n] = act(x`[slot]` Wg_e^T, x`[slot]` Wu_e^T) over the sorted
    /// slots in one pass (gather's tiles and sums; upstream replay.zig:2552
    /// gatherGU).
    #[allow(clippy::too_many_arguments)] // upstream gatherGU's own shape
    pub fn gather_gu(
        &self,
        r: &Run,
        enc: &Encoder<'_>,
        x: &Buf,
        wg: &[Buf],
        wu: &[Buf],
        k: usize,
        n: usize,
        pairs: usize,
        y: &Buf,
    ) {
        if self.skip & 1 != 0 {
            return;
        }
        let bm: usize = if self.expert_bm == 32 || self.expert_bm == 64 {
            self.expert_bm
        } else if pairs >= 512 * 32 {
            64
        } else {
            32
        };
        self.bind(
            enc,
            if bm == 64 { &self.gu64 } else { &self.gu32 },
            &[x, &wg[0], &wg[1], &wg[2], &wu[0], &wu[1], &wu[2], &self.b.off],
        );
        let prm = [pairs as i32, n as i32, k as i32, 512];
        enc.set_value(&prm, 8);
        enc.set_buffer(&y.b, y.off, 9);
        enc.dispatch(
            ((n.div_ceil(64)) as u64 * 128, (pairs / bm + 512) as u64, 1),
            (128, 1, 1),
        );
        if !r.serial {
            enc.barrier();
        }
    }

    /// The block input from streams hn (after hc_norm wrote b.ssp): normed,
    /// down + inject, act, up, the stream mix (upstream replay.zig:2569
    /// hc).
    #[allow(clippy::too_many_arguments)] // upstream hc's own shape
    pub fn hc(
        &self,
        r: &Run,
        enc: &Encoder<'_>,
        m: &Model,
        hn: &Buf,
        w: &crate::replay::Hc,
        rows: usize,
        inj: &Buf,
    ) {
        if self.skip & 16 != 0 {
            return;
        }
        let b = &self.b;
        let nd = w.dw.b.len() / (WIDE * 6 / 32 * 4);
        self.bind(enc, &self.pl[0], &[hn, &b.ssp, &w.scale, &m.t.eps, &b.normed]);
        enc.dispatch((WIDE as u64, rows as u64, 1), (256, 1, 1));
        if !r.serial {
            enc.barrier();
        }
        if self.skip & 8 == 0 {
            // the down projection's 10,240-deep sum in 8 parts, added in order
            let parts: usize = 8;
            self.bind(enc, &self.splitk, &[&w.dw, &w.ds, &w.db, &b.normed]);
            let prm = [WIDE as i32, nd as i32, rows as i32, parts as i32];
            enc.set_value(&prm, 4);
            enc.set_buffer(&b.part.b, b.part.off, 5);
            enc.dispatch(
                ((nd.div_ceil(64)) as u64 * 128, (rows.div_ceil(64)) as u64, parts as u64),
                (128, 1, 1),
            );
            if !r.serial {
                enc.barrier();
            }
            self.bind(enc, &self.parts_sum, &[&b.part]);
            let ps = [parts as i32, (rows * nd) as i32];
            enc.set_value(&ps, 1);
            enc.set_buffer(&b.dn.b, b.dn.off, 2);
            enc.dispatch(((rows * nd) as u64, 1, 1), (256, 1, 1));
            if !r.serial {
                enc.barrier();
            }
        }
        self.bind(enc, &self.pl[1], &[&b.dn]);
        enc.set_value(&(nd as i32), 1);
        enc.set_buffer(&b.hact.b, b.hact.off, 2);
        enc.set_buffer(&inj.b, inj.off, 3);
        enc.dispatch((nd as u64, rows as u64, 1), (256, 1, 1));
        if !r.serial {
            enc.barrier();
        }
        self.qmm(r, enc, &b.hact, &[w.uw.clone(), w.us.clone(), w.ub.clone()], 320, WIDE, rows, &b.up, 0);
        self.bind(enc, &self.pl[2], &[&b.up, &b.normed, &b.mixed]);
        enc.dispatch((D as u64, rows as u64, 1), (256, 1, 1));
        if !r.serial {
            enc.barrier();
        }
    }

    /// Routed experts by expert over the chunk's pairs, the shared expert
    /// dense; outputs in the combine's layout (upstream replay.zig:2610
    /// moe).
    #[allow(clippy::too_many_arguments)] // upstream moe's own shape
    pub fn moe(&self, r: &Run, enc: &Encoder<'_>, l: &crate::replay::Layer, rows: usize) {
        let b = &self.b;
        let pairs = rows * 10;
        if self.skip & 32 != 0 {
            self.gather(r, enc, &b.xs, &l.ex[0..3], D, 640, pairs, &b.g);
            self.gather(r, enc, &b.xs, &l.ex[3..6], D, 640, pairs, &b.u);
            self.gather(r, enc, &b.a, &l.ex[12..15], 640, D, pairs, &b.ds);
            return;
        }
        if self.skip & 64 == 0 {
            self.bind(enc, &self.router_mm, &[&l.router, &b.mixed]);
        } else {
            self.bind(enc, &self.pl[10], &[&b.lg, &b.lg]);
        }
        let rp = [D as i32, 513, rows as i32];
        enc.set_value(&rp, 2);
        enc.set_buffer(&b.lg.b, b.lg.off, 3);
        if self.skip & 64 == 0 {
            enc.dispatch(
                ((513usize.div_ceil(64)) as u64 * 128, (rows.div_ceil(64)) as u64, 1),
                (128, 1, 1),
            );
        } else {
            enc.dispatch((1, 1, 1), (1, 1, 1));
        }
        if !r.serial {
            enc.barrier();
        }
        if self.skip & 128 == 0 {
            self.bind(enc, &self.pl[4], &[&b.lg, &b.pick, &b.wts, &b.cnt]);
            enc.dispatch((32, rows as u64, 1), (32, 1, 1));
            if !r.serial {
                enc.barrier();
            }
            self.bind(enc, &self.pl[5], &[&b.cnt, &b.off, &b.cur]);
            enc.dispatch((512, 1, 1), (512, 1, 1));
            if !r.serial {
                enc.barrier();
            }
            self.bind(enc, &self.pl[6], &[&b.pick, &b.cur, &b.row_of]);
            enc.set_value(&(pairs as i32), 3);
            enc.dispatch((pairs as u64, 1, 1), (256, 1, 1));
            if !r.serial {
                enc.barrier();
            }
        }
        if self.skip & 256 == 0 {
            self.bind(enc, &self.pl[7], &[&b.mixed, &b.row_of, &b.xs]);
            enc.dispatch(((D / 8) as u64, pairs as u64, 1), (64, 1, 1));
            if !r.serial {
                enc.barrier();
            }
        }
        if self.fused_gu {
            self.gather_gu(r, enc, &b.xs, &l.ex[0..3], &l.ex[3..6], D, 640, pairs, &b.a);
        } else {
            self.gather(r, enc, &b.xs, &l.ex[0..3], D, 640, pairs, &b.g);
            self.gather(r, enc, &b.xs, &l.ex[3..6], D, 640, pairs, &b.u);
            self.bind(enc, &self.pl[8], &[&b.g, &b.u, &b.a]);
            enc.dispatch(((pairs * 640) as u64, 1, 1), (256, 1, 1));
            if !r.serial {
                enc.barrier();
            }
        }
        self.gather(r, enc, &b.a, &l.ex[12..15], 640, D, pairs, &b.ds);
        if self.skip & 256 == 0 {
            self.bind(enc, &self.pl[9], &[&b.ds, &b.row_of, &b.ydown]);
            enc.dispatch(((D / 8) as u64, pairs as u64, 1), (64, 1, 1));
            if !r.serial {
                enc.barrier();
            }
        }
        if self.skip & 512 != 0 {
            return;
        }
        self.qmm(r, enc, &b.mixed, &[l.ex[6].clone(), l.ex[7].clone(), l.ex[8].clone()], D, 640, rows, &b.sg, 0);
        self.qmm(r, enc, &b.mixed, &[l.ex[9].clone(), l.ex[10].clone(), l.ex[11].clone()], D, 640, rows, &b.su, 0);
        self.bind(enc, &self.pl[8], &[&b.sg, &b.su, &b.sa]);
        enc.dispatch(((rows * 640) as u64, 1, 1), (256, 1, 1));
        if !r.serial {
            enc.barrier();
        }
        self.qmm(
            r,
            enc,
            &b.sa,
            &[l.ex[15].clone(), l.ex[16].clone(), l.ex[17].clone()],
            640,
            D,
            rows,
            &Buf { b: b.ydown.b.clone(), off: 10 * D * 2 },
            11 * D,
        );
    }

    pub fn copy_words(&self, r: &Run, enc: &Encoder<'_>, src: &Buf, dst: &Buf, words: usize) {
        self.bind(enc, &self.pl[10], &[src, dst]);
        enc.dispatch((words as u64, 1, 1), (256, 1, 1));
        if !r.serial {
            enc.barrier();
        }
    }

    /// A chunk's host inputs at position `pos`: token ids, positions, the
    /// cache meta, the n-gram ids after `hist` (upstream replay.zig:2846
    /// prep).
    pub fn prep(&mut self, m: &Model, tokens: &[u32], pos: usize, hist: [i64; 2]) -> Result<()> {
        let b = &mut self.b;
        let rows = tokens.len();
        {
            let mut b_ids = b.ids.b.clone();
            let at = b.ids.off;
            let bytes = &mut b_ids.as_mut_ptr_bytes()[at..at + rows * 4];
            let ids: &mut [u32] =
                unsafe { std::slice::from_raw_parts_mut(bytes.as_ptr() as *mut u32, rows) };
            ids.copy_from_slice(tokens);
        }
        {
            let mut b_pos = b.pos.b.clone();
            let mut b_nk = b.nk.b.clone();
            {
                let p = buf_i32(&mut b_pos, PMAX);
                for (i, v) in p.iter_mut().enumerate().take(rows) {
                    *v = (pos + i) as i32;
                }
            }
            {
                let nk = buf_i32(&mut b_nk, PMAX);
                for (i, v) in nk.iter_mut().enumerate().take(rows) {
                    *v = (pos + i + 1) as i32;
                }
            }
        }
        {
            let mut b_kv = b.kvmeta.b.clone();
            let at = b.kvmeta.off;
            let bytes = &mut b_kv.as_mut_ptr_bytes()[at..at + 12];
            let kvm: &mut [u32] =
                unsafe { std::slice::from_raw_parts_mut(bytes.as_ptr() as *mut u32, 3) };
            kvm[0] = pos as u32;
            kvm[1] = CAP as u32;
            kvm[2] = rows as u32;
        }
        {
            let mut b_rows = b.rows.b.clone();
            buf_i32(&mut b_rows, 1)[0] = rows as i32;
        }
        let pp_mult = m.ple.mult;
        let pp_sizes = m.ple.sizes;
        let pp_offsets = m.ple.offsets;
        let pp_eos = m.ple.eos;
        let mut seq = vec![0i64; 2 + rows];
        seq[0] = hist[0];
        seq[1] = hist[1];
        for (i, tok) in tokens.iter().enumerate() {
            seq[2 + i] = *tok as i64;
        }
        let mut b_pids = b.pids.b.clone();
        let at = b.pids.off;
        let n = 16 * PMAX;
        {
            let bytes = &mut b_pids.as_mut_ptr_bytes()[at..at + n * 4];
            let out: &mut [u32] =
                unsafe { std::slice::from_raw_parts_mut(bytes.as_ptr() as *mut u32, n) };
            let mut last_eos: i64 = -1;
            if seq[0] == pp_eos {
                last_eos = 0;
            }
            if seq[1] == pp_eos {
                last_eos = 1;
            }
            for row in 0..rows {
                let at = 2 + row;
                let in_seg = at as i64 - (last_eos + 1);
                let mut sh = [0i64; 3];
                for s in 0..3 {
                    sh[s] = if in_seg >= s as i64 { seq[at - s] } else { pp_eos };
                }
                for ng in 2..4 {
                    let mut mixed: i64 = sh[0].wrapping_mul(pp_mult[0]);
                    for q in 1..ng {
                        mixed ^= sh[q].wrapping_mul(pp_mult[q]);
                    }
                    for k in 0..8 {
                        let hh = (ng - 2) * 8 + k;
                        out[row * 16 + hh] =
                            (mixed.rem_euclid(pp_sizes[hh]) + pp_offsets[hh]) as u32;
                    }
                }
                if seq[at] == pp_eos {
                    last_eos = at as i64;
                }
            }
        }
        Ok(())
    }
}

/// One staggered segment of a chunk: its prompt, rows and first position;
/// the DeltaNet state slot and row it reads and the slot it writes
/// (row 0); its stream index and the hyper-connection write still pending
/// (upstream replay.zig:2753  Seg).
struct Seg<'a> {
    p: &'a mut Prompt,
    rows: usize,
    pos: usize,
    ra: usize,
    rr: usize,
    wa: usize,
    cur: usize,
    pending: bool,
    /// segment rows after which the DeltaNet layers write their states to
    /// m.marks (0: none)
    mk: [i32; MARKS],
}

/// The DeltaNet pre and scan kernels' mark arguments: the segment's mark
/// rows and layer `li`'s slots (any buffer when unmarked; upstream
/// replay.zig:2772  bindMarks).
fn bind_marks(
    enc: &Encoder<'_>,
    m: &Model,
    mk: &[i32; MARKS],
    li: usize,
    rows_at: usize,
    buf_at: usize,
    scan: bool,
) {
    enc.set_value(mk, rows_at);
    let fallback = &m.layers[0].cs[0];
    let b = match &m.marks {
        Some(k) => {
            if scan {
                k.so_at(li, 0)
            } else {
                k.cs_at(li, 0)
            }
        }
        None => fallback.clone(),
    };
    enc.set_buffer(&b.b, b.off, buf_at);
}

impl<'a> Seg<'a> {
    /// A segment's layer i up to its mixer: the pending expert write (or
    /// the n-gram block at layer 1) and the attention hyper-connection
    /// (upstream replay.zig:2810  segPre).
    fn pre(&mut self, r: &Run, enc: &Encoder<'_>, m: &Model, i: usize) -> Result<()> {
        let p = &mut *self.p;
        let b = &p.b;
        let rows = self.rows;
        let l = &m.layers[i];
        if i == 1 {
            if self.pending {
                r.call_rows(
                    enc,
                    "q4_hc_norm_grouped#[10240]",
                    rows,
                    &[
                        b.h[self.cur].clone(),
                        b.inj_m.clone(),
                        b.ydown.clone(),
                        b.wts.clone(),
                        b.lg.clone(),
                    ],
                    &[b.h[1 - self.cur].clone(), b.ssp.clone()],
                )?;
                self.cur = 1 - self.cur;
            }
            self.pending = false;
            let pp = &m.ple;
            let mut tabs: Vec<Buf> = Vec::with_capacity(2 + 3 * GROUPS);
            tabs.push(b.pids.clone());
            tabs.push(pp.starts.clone());
            for table in pp.tables.iter().take(3 * GROUPS) {
                tabs.push(table.clone());
            }
            r.call_rows(enc, "qa_ple_lookup@ple", rows, &tabs, std::slice::from_ref(&b.emb))?;
            p.qmm(r, enc, &b.emb, &p.ple_kv, D, 12800, rows, &b.kvp, 0);
            r.call_rows(
                enc,
                "q4_ple_gate@ple",
                rows,
                &[
                    b.kvp.clone(),
                    b.h[self.cur].clone(),
                    pp.ks.clone(),
                    pp.qs.clone(),
                    pp.cs.clone(),
                    m.t.eps.clone(),
                ],
                &[b.gated.clone(), Buf { b: b.cin.b.clone(), off: PLE_TAIL * WIDE * 2 }],
            )?;
            r.call_rows(
                enc,
                "q4_ple_conv@ple",
                rows,
                &[b.cin.clone(), pp.conv.clone(), b.gated.clone(), b.h[self.cur].clone()],
                std::slice::from_ref(&b.hout),
            )?;
            r.call_rows(
                enc,
                "q4_hc_norm_none#[10240]",
                rows,
                std::slice::from_ref(&b.hout),
                &[b.h[1 - self.cur].clone(), b.ssp.clone()],
            )?;
        } else if !self.pending {
            r.call_rows(
                enc,
                "q4_hc_norm_none#[10240]",
                rows,
                std::slice::from_ref(&b.h[self.cur]),
                &[b.h[1 - self.cur].clone(), b.ssp.clone()],
            )?;
        } else {
            r.call_rows(
                enc,
                "q4_hc_norm_grouped#[10240]",
                rows,
                &[
                    b.h[self.cur].clone(),
                    b.inj_m.clone(),
                    b.ydown.clone(),
                    b.wts.clone(),
                    b.lg.clone(),
                ],
                &[b.h[1 - self.cur].clone(), b.ssp.clone()],
            )?;
        }
        self.cur = 1 - self.cur;
        p.hc(r, enc, m, &b.h[self.cur], &l.ahc, rows, &b.inj_a);
        Ok(())
    }

    /// A segment's layer-i mixer, DeltaNet or attention, at the segment's
    /// position and state slots (upstream replay.zig:2855  segMixer).
    fn mixer(&mut self, r: &Run, enc: &Encoder<'_>, m: &mut Model, i: usize) -> Result<()> {
        let p = &mut *self.p;
        let b = &p.b;
        let rows = self.rows;
        let pos = self.pos;
        if m.layers[i].linear {
            p.qmm(r, enc, &b.mixed, &p.proj[i], D, 16480, rows, &b.p, 0);
            let (cs_in, so_in, conv, alog, dt, so_wa, norm) = {
                let l = &m.layers[i];
                (
                    Buf { b: l.cs[self.ra].b.clone(), off: l.cs[self.ra].off + self.rr * crate::replay::CS_ROW },
                    Buf { b: l.so[self.ra].b.clone(), off: l.so[self.ra].off + self.rr * crate::replay::SO_ROW },
                    l.conv.clone(),
                    l.alog.clone(),
                    l.dt.clone(),
                    Buf { b: l.so[self.wa].b.clone(), off: l.so[self.wa].off },
                    l.norm.clone(),
                )
            };
            let cs_wa = { let l = &m.layers[i]; l.cs[self.wa].clone() };
            if p.skip & 2 == 0 {
                let ri: i32 = rows as i32;
                let li = m.layers[..i].iter().filter(|l| l.linear).count();
                p.bind(enc, &p.pl[11], &[&b.p, &cs_in, &conv, &alog, &dt]);
                enc.set_value(&ri, 5);
                for (j, bb) in [&b.qn, &b.kn, &b.v, &b.gg, &b.beta, &cs_wa].iter().enumerate() {
                    enc.set_buffer(&bb.b, bb.off, 6 + j);
                }
                bind_marks(enc, m, &self.mk, li, 12, 13, false);
                enc.dispatch(((80 * 128) as u64, rows as u64, 1), (128, 1, 1));
                if !r.serial {
                    enc.barrier();
                }
                let scan: usize = if p.scan4 && p.scan8 {
                    15
                } else if p.scan4 {
                    14
                } else {
                    12
                };
                p.bind(enc, &p.pl[scan], &[&b.qn, &b.kn, &b.v, &b.gg, &b.beta, &so_in]);
                enc.set_value(&ri, 6);
                enc.set_buffer(&b.ys.b, b.ys.off, 7);
                enc.set_buffer(&so_wa.b, so_wa.off, 8);
                bind_marks(enc, m, &self.mk, li, 9, 10, true);
                match scan {
                    15 => enc.dispatch(((48 * 2 * 256) as u64, 1, 1), (256, 1, 1)),
                    14 => enc.dispatch(((48 * 4 * 256) as u64, 1, 1), (256, 1, 1)),
                    _ => enc.dispatch(((48 * 4 * 1024) as u64, 1, 1), (1024, 1, 1)),
                }
                if !r.serial {
                    enc.barrier();
                }
                let (eps, ys_out) = (m.t.eps.clone(), m.t.log2base.clone());
                let _ = eps;
                let _ = ys_out;
                p.bind(enc, &p.pl[13], &[&b.ys, &b.p, &norm, &m.t.eps, &b.gout]);
                enc.dispatch(((48 * 128) as u64, rows as u64, 1), (128, 1, 1));
                if !r.serial {
                    enc.barrier();
                }
            }
            p.qmm(r, enc, &b.gout, &p.out[i], 6144, D, rows, &b.branch, 0);
        } else {
            p.qmm(r, enc, &b.mixed, &p.proj[i], D, 13952, rows, &b.p, 0);
            let (qn, kn, iqn, keys, vals, raw) = {
                let l = &m.layers[i];
                (l.qn.clone(), l.kn.clone(), l.iqn.clone(), l.keys.clone(), l.vals.clone(), l.raw.clone())
            };
            r.call_rows(
                enc,
                "q4_attn_prep@att",
                rows,
                &[
                    b.p.clone(),
                    b.pos.clone(),
                    qn.clone(),
                    kn.clone(),
                    iqn.clone(),
                    m.t.eps.clone(),
                    m.t.log2base.clone(),
                ],
                &[b.q.clone(), b.kout.clone(), b.iq.clone()],
            )?;
            let glue = r.glue.as_ref().expect("compileGlue");
            enc.set_pipeline(&glue.kv);
            for (j, bb) in [&b.kout, &b.p, &keys, &vals, &raw, &b.kvmeta].iter().enumerate() {
                enc.set_buffer(&bb.b, bb.off, j);
            }
            enc.dispatch(((512 * rows) as u64, 1, 1), (256, 1, 1));
            if !r.serial {
                enc.barrier();
            }
            // the host-run selection's metadata first (it moves the layer's
            // pooled_n); the buffers clone out of the mutable borrows
            let mut selected: Option<(Buf, Buf, Buf, Buf)> = None;
            let fast = p.fast_attn && p.skip & 4 == 0;
            let scores_nax = p.scores_nax.clone();
            if let Some(sl) = p.sel.as_mut() {
                let any = sl.meta(pos, rows);
                if any {
                    let (iq, eps, l2b) =
                        (b.iq.clone(), m.t.eps.clone(), m.t.log2base.clone());
                    if fast {
                        sl.nax_scores = Some(scores_nax);
                    }
                    let l_mut = &mut m.layers[i];
                    let enc_res = sl.encode(
                        r.serial,
                        &r.shapes,
                        enc,
                        l_mut,
                        &iq,
                        &eps,
                        &l2b,
                        pos,
                        rows,
                    );
                    if fast {
                        sl.nax_scores = None;
                    }
                    enc_res?;
                    selected = Some((
                        sl.keys.clone(),
                        sl.counts.clone(),
                        sl.sparse.clone(),
                        Buf { b: sl.ids_shape.clone(), off: 0 },
                    ));
                }
            }
            let sparse = selected.is_some();
            if sparse && p.skip & 1024 != 0 {
                // timing knock-out: no attention for chunks with rows past the dense range
            } else if p.fast_attn && p.skip & 4 == 0 && selected.is_some() {
                let (keys_sel, counts, sparse_bits, _ids) = selected.clone().unwrap();
                p.bind(
                    enc,
                    &p.sattn,
                    &[&b.q, &keys, &vals, &keys_sel, &counts, &sparse_bits, &b.p, &m.t.scale],
                );
                enc.set_value(&(CAP as i32), 8);
                enc.set_buffer(&b.aout.b, b.aout.off, 9);
                enc.dispatch(((rows * 128) as u64, 2, 1), (128, 1, 1));
                if !r.serial {
                    enc.barrier();
                }
            } else if sparse {
                let (keys_sel, counts, sparse_bits, ids_shape) = selected.unwrap();
                let dense_ids = r.shapes.borrow().get("IDS_shape").cloned();
                r.shapes.borrow_mut().insert("IDS_shape".into(), ids_shape.b);
                r.call_rows(
                    enc,
                    "q4_attn_parts#[24, 256]",
                    rows,
                    &[b.q.clone(), keys.clone(), vals.clone(), keys_sel, counts, sparse_bits, m.t.scale.clone()],
                    &[b.po.clone(), b.pm.clone()],
                )?;
                if let Some(d) = dense_ids {
                    r.shapes.borrow_mut().insert("IDS_shape".into(), d);
                }
                r.call_rows(
                    enc,
                    "q4_attn_merge_gate#[24, 16, 256]",
                    rows,
                    &[b.po.clone(), b.pm.clone(), b.p.clone()],
                    std::slice::from_ref(&b.aout),
                )?;
            } else if p.skip & 4 == 0 {
                p.bind(enc, &p.attn256, &[&b.q, &keys, &vals, &b.p]);
                let ap = [rows as i32, (pos + rows) as i32, pos as i32, CAP as i32];
                enc.set_value(&ap, 4);
                enc.set_buffer(&m.t.scale.b, m.t.scale.off, 5);
                enc.set_buffer(&b.aout.b, b.aout.off, 6);
                enc.dispatch(((rows.div_ceil(64)) as u64 * 128, 24, 1), (128, 1, 1));
                if !r.serial {
                    enc.barrier();
                }
            }
            p.qmm(r, enc, &b.aout, &p.out[i], 6144, D, rows, &b.branch, 0);
        }
        Ok(())
    }

    /// A segment's layer i after its mixer: the branch write, the MLP
    /// hyper-connection and the experts (upstream replay.zig:2943
    /// segPost).
    fn post(&mut self, r: &Run, enc: &Encoder<'_>, m: &Model, i: usize) -> Result<()> {
        let p = &mut *self.p;
        let b = &p.b;
        let rows = self.rows;
        r.call_rows(
            enc,
            "q4_hc_norm_plain#[10240]",
            rows,
            &[b.h[self.cur].clone(), b.inj_a.clone(), b.branch.clone()],
            &[b.h[1 - self.cur].clone(), b.ssp.clone()],
        )?;
        self.cur = 1 - self.cur;
        let l = &m.layers[i];
        p.hc(r, enc, m, &b.h[self.cur], &l.mhc, rows, &b.inj_m);
        p.moe(r, enc, l, rows);
        self.pending = true;
        Ok(())
    }
}


/// Flash Next's hooks for the segments runner: a segment's embedding,
/// layer parts and final streams, encoded into its lane's encoder. Layer 1
/// waits ahead of the n-gram block, which reads the segment before's last
/// gate rows (upstream replay.zig:3030  Hooks).
struct Hooks<'a> {
    r: &'a Run,
    m: &'a mut Model,
    segs: Vec<Seg<'a>>,
}

impl SegmentsHooks for Hooks<'_> {
    fn begin(&mut self, lane: &mut Lane) -> std::result::Result<(), String> {
        let k = lane.k;
        let enc = lane.pass.encoder();
        let s = &mut self.segs[k];
        let p = &mut *s.p;
        let b = &p.b;
        let m = &*self.m;
        let rows = s.rows;
        p.run()
            .call_rows(
                &enc,
                "qa_embed_rows@embed",
                rows,
                &[b.ids.clone(), m.embed[0].clone(), m.embed[1].clone(), m.embed[2].clone()],
                std::slice::from_ref(&b.h[0]),
            )
            .map_err(|e| e.to_string())
    }

    fn wait(&self, i: usize) -> SegWait {
        if i == 1 {
            SegWait::Pre
        } else {
            SegWait::Mixer
        }
    }

    fn handoff(&mut self, lane: &mut Lane, i: usize) -> std::result::Result<(), String> {
        if i != 1 {
            return Ok(());
        }
        let k = lane.k;
        let enc = lane.pass.encoder();
        // the segment before's last gate rows into this segment's conv tail
        let (cin_prev, cin) = {
            let prev = &self.segs[k - 1];
            (
                Buf {
                    b: prev.p.b.cin.b.clone(),
                    off: prev.p.b.cin.off + prev.rows * WIDE * 2,
                },
                self.segs[k].p.b.cin.clone(),
            )
        };
        let r = self.r;
        let p = &mut self.segs[k].p;
        p.copy_words(r, &enc, &cin_prev, &cin, PLE_TAIL * WIDE * 2 / 4);
        Ok(())
    }

    fn pre(&mut self, lane: &mut Lane, i: usize) -> std::result::Result<(), String> {
        let k = lane.k;
        let enc = lane.pass.encoder();
        let s = &mut self.segs[k];
        let r = self.r;
        let m = &*self.m;
        s.pre(r, &enc, m, i).map_err(|e| e.to_string())
    }

    fn mixer(&mut self, lane: &mut Lane, i: usize) -> std::result::Result<(), String> {
        let k = lane.k;
        let enc = lane.pass.encoder();
        let s = &mut self.segs[k];
        let r = self.r;
        s.mixer(r, &enc, self.m, i).map_err(|e| e.to_string())
    }

    fn post(&mut self, lane: &mut Lane, i: usize) -> std::result::Result<(), String> {
        let k = lane.k;
        let enc = lane.pass.encoder();
        let s = &mut self.segs[k];
        let r = self.r;
        let m = &*self.m;
        s.post(r, &enc, m, i).map_err(|e| e.to_string())
    }

    /// Every segment's final streams (the MTP head's prompt keys read
    /// them); the head on the last one's last row (upstream replay.zig:3056
    /// finish).
    fn finish(&mut self, lane: &mut Lane) -> std::result::Result<(), String> {
        let k = lane.k;
        let last = k + 1 < self.segs.len();
        let enc = lane.pass.encoder();
        let s = &mut self.segs[k];
        let p = &mut *s.p;
        let r = self.r;
        let b = &p.b;
        let rows = s.rows;
        r.call_rows(
            &enc,
            "q4_hc_norm_grouped#[10240]",
            rows,
            &[
                b.h[s.cur].clone(),
                b.inj_m.clone(),
                b.ydown.clone(),
                b.wts.clone(),
                b.lg.clone(),
            ],
            &[b.h[1 - s.cur].clone(), b.ssp.clone()],
        )
        .map_err(|e| e.to_string())?;
        s.cur = 1 - s.cur;
        p.last = b.h[s.cur].clone();
        if last {
            return Ok(());
        }
        let m = &mut *self.m;
        m.last = p.last.clone();
        p.hc(r, &enc, m, &b.h[s.cur], &m.mix, rows, &b.inj_a);
        r.rows.set(1);
        let mut mdims = m.t.mdims.b.clone();
        buf_i32(&mut mdims, 2)[0] = 1;
        let mixed_last = Buf { b: b.mixed.b.clone(), off: b.mixed.off + (rows - 1) * D * 2 };
        let res = m.lane(r, &enc, &mixed_last, D, &m.head, "lane_qmm_bytes_grouped@head", &m.t.logits);
        res.map_err(|e| e.to_string())?;
        let glue = r.glue.as_ref().expect("compileGlue");
        enc.set_pipeline(&glue.argmax);
        enc.set_buffer(&m.t.logits.b, 0, 0);
        enc.set_buffer(&m.t.picks.b, 0, 1);
        enc.set_buffer(&m.t.vocab.b, 0, 2);
        enc.dispatch((1024, 1, 1), (1024, 1, 1));
        Ok(())
    }
}

/// Why a chunk refused (upstream's Marks/Segments/ChunkSize errors).
#[derive(Debug, PartialEq)]
pub enum ChunkError {
    /// more marks than MARKS, or marks without the model's mark slots
    Marks,
    /// a segment count outside 1..=MAX
    Segments,
    /// the chunk's rows don't fit the segments
    ChunkSize,
}

impl std::fmt::Display for ChunkError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ChunkError::Marks => write!(f, "the chunk takes up to {MARKS} marks and their slots"),
            ChunkError::Segments => write!(f, "the chunk takes 1..={} segments", SEGMENTS_MAX),
            ChunkError::ChunkSize => write!(f, "the chunk's rows don't fit the segments"),
        }
    }
}

impl std::error::Error for ChunkError {}

/// A chunk as one to MAX staggered segments, one queue each: segment k runs
/// each layer's mixer after segment k-1's, so one segment's scan and glue
/// run beside another's matrix work. Each segment does what a serial chunk
/// of its rows does, so the output equals chunk calls in order. ps`[0]` is
/// this prompt, on the run's queue; the others are siblings. Returns the
/// greedy token after the chunk (upstream replay.zig:3091  chunkN +
/// chunkMarked).
pub fn chunk_marked(
    r: &Run,
    ps: Vec<&mut Prompt>,
    m: &mut Model,
    tokens: &[u32],
    marks: &[u32],
) -> std::result::Result<u32, ChunkError> {
    let n_segs = ps.len();
    let mut ps = ps;
    if marks.len() > MARKS || (!marks.is_empty() && m.marks.is_none()) {
        return Err(ChunkError::Marks);
    }
    if n_segs == 0 || n_segs > SEGMENTS_MAX {
        return Err(ChunkError::Segments);
    }
    let n = tokens.len();
    if n < n_segs || n > n_segs * PMAX {
        return Err(ChunkError::ChunkSize);
    }
    let a = m.state;
    let mut queues: Vec<Queue> = Vec::with_capacity(n_segs);
    let mut mk_rows: Vec<[i32; MARKS]> = Vec::with_capacity(n_segs);
    for (k, pk) in ps.iter_mut().enumerate() {
        let at = tensorfold_core::stagger::start(n, n_segs, k);
        let rows = tensorfold_core::stagger::rows(n, n_segs, k);
        let mut hist = m.ple.hist; // the two tokens before the segment
        for tok in &tokens[at - at.min(2)..at] {
            hist = [hist[1], *tok as i64];
        }
        pk.prep(m, &tokens[at..at + rows], m.pos + at, hist).map_err(|_| ChunkError::ChunkSize)?;
        let q = if k == 0 {
            r.gpu.queue()
        } else {
            pk.seg_queue.get_or_insert_with(|| r.device().new_queue()).clone()
        };
        queues.push(q);
        let mut mk = [0i32; MARKS];
        for (j, mark) in marks.iter().enumerate() {
            let mark = *mark as usize;
            if mark > at && mark <= at + rows {
                mk[j] = (mark - at) as i32;
            }
        }
        mk_rows.push(mk);
    }
    // the segments, over the prepared prompts (one mutable pass over the
    // slice's disjoint elements)
    let mut segs: Vec<Seg> = Vec::with_capacity(n_segs);
    {
        let pos0 = m.pos;
        let state_row = m.state_row;
        let all: Vec<&mut Prompt> = std::mem::take(&mut ps);
        for (k, p) in all.into_iter().enumerate() {
            let at = tensorfold_core::stagger::start(n, n_segs, k);
            let rows = tensorfold_core::stagger::rows(n, n_segs, k);
            let ra = if k % 2 == 0 { a } else { 1 - a };
            segs.push(Seg {
                p,
                rows,
                pos: pos0 + at,
                ra,
                rr: if k == 0 { state_row } else { 0 },
                wa: 1 - ra,
                cur: 0,
                pending: false,
                mk: mk_rows[k],
            });
        }
    }
    let mut hooks = Hooks { r, m, segs };
    let serial = r.serial;
    let device = r.device().clone();
    let gpu = tensorfold_core::segments::run(&device, &queues, LAYERS, serial, &mut hooks)
        .map_err(|_| ChunkError::Segments)?;
    let m = &mut *hooks.m;
    m.gpu_seconds += gpu;
    // the state lands in the last segment's write slot
    m.state = if n_segs % 2 == 0 { a } else { 1 - a }; // each segment flipped it once
    m.state_row = 0;
    m.pos += n;
    {
        // the last segment's tail becomes the model's
        let last = n_segs - 1;
        let rows_last = tensorfold_core::stagger::rows(n, n_segs, last);
        let tail = PLE_TAIL * WIDE * 2;
        let src = {
            let cin = &hooks.segs[last].p.b.cin;
            let mut b = cin.b.clone();
            let at = cin.off;
            b.as_mut_ptr_bytes()[at + rows_last * WIDE * 2..at + (rows_last + PLE_TAIL) * WIDE * 2]
                .to_vec()
        };
        let mut dst = m.ple.cin.b.clone();
        let at = m.ple.cin.off;
        dst.as_mut_ptr_bytes()[at..at + tail].copy_from_slice(&src);
    }
    for tok in tokens {
        m.ple.hist = [m.ple.hist[1], *tok as i64];
    }
    let picks = &m.t.picks;
    let mut b = picks.b.clone();
    let at = picks.off;
    let bytes = &b.as_mut_ptr_bytes()[at..at + 4];
    Ok(u32::from_le_bytes(bytes.try_into().unwrap()))
}

/// A chunk as one serial chunk of up to PMAX rows (upstream replay.zig:2749
/// chunk).
pub fn chunk(
    r: &Run,
    p: &mut Prompt,
    m: &mut Model,
    tokens: &[u32],
) -> std::result::Result<u32, ChunkError> {
    chunk_marked(r, vec![p], m, tokens, &[])
}

/// The MTP head's keys and values for prompt rows start .. start + n from
/// their streams (n rows of `streams`) and next tokens: the head's layer up
/// to its cache write, at prompt widths. The head's full layer runs later
/// on the last prompt row, with the first generated token (upstream
/// replay.zig:3322  mtpKeys).
pub fn mtp_keys(
    r: &Run,
    p: &mut Prompt,
    m: &mut Model,
    start: usize,
    nexts: &[u32],
    streams: &Buf,
) -> Result<()> {
    let b = &p.b;
    let n = nexts.len();
    if n == 0 {
        return Ok(());
    }
    if n > PMAX {
        return Err(Error::Arity("mtp_keys: rows past PMAX".into()));
    }
    {
        let mut ids = b.mids.b.clone();
        let at = b.mids.off;
        let bytes = &mut ids.as_mut_ptr_bytes()[at..at + n * 4];
        let dst: &mut [u32] =
            unsafe { std::slice::from_raw_parts_mut(bytes.as_ptr() as *mut u32, n) };
        dst.copy_from_slice(nexts);
    }
    {
        let mut b_pos = b.pos.b.clone();
        let pos_v = buf_i32(&mut b_pos, PMAX);
        for (i, v) in pos_v.iter_mut().enumerate().take(n) {
            *v = (start + i) as i32;
        }
    }
    {
        let mut b_kv = b.kvmeta.b.clone();
        let at = b.kvmeta.off;
        let bytes = &mut b_kv.as_mut_ptr_bytes()[at..at + 12];
        let kvm: &mut [u32] =
            unsafe { std::slice::from_raw_parts_mut(bytes.as_ptr() as *mut u32, 3) };
        kvm[0] = start as u32;
        kvm[1] = CAP as u32;
        kvm[2] = n as u32;
    }
    {
        let mut b_add = b.n_add.b.clone();
        let at = b.n_add.off;
        let bytes = &mut b_add.as_mut_ptr_bytes()[at..at + 4];
        let nv: &mut [u32] =
            unsafe { std::slice::from_raw_parts_mut(bytes.as_ptr() as *mut u32, 1) };
        nv[0] = (n * WIDE) as u32;
    }
    let h = &m.mtp;
    let pass = r.gpu.command().compute();
    {
        let enc = pass.encoder();
        r.call_rows(
            &enc,
            "mtp:qa_embed_rows@embed",
            n,
            &[b.mids.clone(), m.embed[0].clone(), m.embed[1].clone(), m.embed[2].clone()],
            std::slice::from_ref(&b.emb),
        )?;
        r.call_rows(
            &enc,
            "mtp:q4_rms_rows@mtp.enorm",
            n,
            &[b.emb.clone(), h.enorm.clone(), m.t.eps.clone()],
            std::slice::from_ref(&b.branch),
        )?;
        if let Some(w) = &p.mtp_w {
            p.qmm(r, &enc, &b.branch, &w[1], D, D, n, &b.aout, 0);
        } else {
            r.dense_rows(&enc, &b.branch, D, &h.fce, n, &b.aout);
        }
        r.call_rows(
            &enc,
            "mtp:q4_rms_rows@mtp.hnorm",
            n,
            &[streams.clone(), h.hnorm.clone(), m.t.eps.clone()],
            std::slice::from_ref(&b.normed),
        )?;
        if let Some(w) = &p.mtp_w {
            p.qmm(r, &enc, &b.normed, &w[2], D, D, 4 * n, &b.gated, 0);
        } else {
            r.dense_rows(&enc, &b.normed, D, &h.fch, 4 * n, &b.gated);
        }
        let glue = r.glue.as_ref().expect("compileGlue");
        p.bind(&enc, &glue.add, &[&b.aout, &b.gated, &b.xs, &b.n_add]);
        enc.dispatch(((n * WIDE) as u64, 1, 1), (256, 1, 1));
        if !r.serial {
            enc.barrier();
        }
        r.call_rows(
            &enc,
            "mtp:q4_hc_norm_none#[10240]",
            n,
            std::slice::from_ref(&b.xs),
            &[b.hout.clone(), b.ssp.clone()],
        )?;
        p.hc(r, &enc, m, &b.hout, &h.ahc, n, &b.inj_a);
        if let Some(w) = &p.mtp_w {
            p.qmm(r, &enc, &b.mixed, &w[0], D, 13952, n, &b.p, 0);
        } else {
            r.dense_rows(&enc, &b.mixed, D, &h.proj, n, &b.p);
        }
        r.call_rows(
            &enc,
            "mtp:q4_attn_prep@mtp.att",
            n,
            &[
                b.p.clone(),
                b.pos.clone(),
                h.qn.clone(),
                h.kn.clone(),
                h.iqn.clone(),
                m.t.eps.clone(),
                m.t.log2base.clone(),
            ],
            &[b.q.clone(), b.kout.clone(), b.iq.clone()],
        )?;
        let glue = r.glue.as_ref().expect("compileGlue");
        p.bind(&enc, &glue.kv, &[&b.kout, &b.p, &h.keys, &h.vals, &h.raw, &b.kvmeta]);
        enc.dispatch(((512 * n) as u64, 1, 1), (256, 1, 1));
        if !r.serial {
            enc.barrier();
        }
    }
    let (start, end) = pass.submit_spanned().map_err(Error::GpuFailed)?;
    m.gpu_seconds += end - start;
    let _ = start;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::replay::test_support::dummy_model;

    /// The chunk buffers' layout (upstream buffers()'s R = PMAX sizes).
    #[test]
    fn the_chunk_buffers_pin() {
        let Some(gpu) = tensorfold_metal::Gpu::open() else {
            eprintln!("no gpu; the buffers test skips");
            return;
        };
        let gpu = gpu;
        let mut r = Run::init(gpu.clone());
        let b = buffers(&mut r).unwrap();
        assert!(b.sizes_pin(), "the chunk buffers' sizes");
        // the heads and projections' shapes the kernels index
        assert_eq!(PMAX * 24 * 256 * 2, b.q.b.len());
        assert_eq!(PMAX * 2 * 256 * 2, b.kout.b.len());
        assert_eq!(PMAX * 16480 * 2, b.p.b.len());
        assert_eq!(PMAX * 11 * D * 2, b.ydown.b.len());
        assert_eq!((PLE_TAIL + PMAX) * WIDE * 2, b.cin.b.len());
        assert_eq!(512 * 4, b.cnt.b.len());
        assert_eq!(513 * 4, b.off.b.len());
    }

    /// prep's n-gram ids: the eos tracking rides the whole chunk's tokens
    /// (the parity with Model::ple_ids on an eos-free window, and the eos
    /// restart the decode's ids can't see).
    #[test]
    fn prep_tracks_the_ngram_history() {
        let Some(gpu) = tensorfold_metal::Gpu::open() else {
            eprintln!("no gpu; the prep test skips");
            return;
        };
        let mut r = Run::init(gpu.clone());
        let mut m = dummy_model(&mut r, 4, 3);
        m.ple.eos = 5;
        m.ple.mult = [3, 5, 7];
        for k in 0..16 {
            m.ple.sizes[k] = 97 + k as i64;
            m.ple.offsets[k] = 1000 * (k as i64 + 1);
        }
        let mut p = Prompt {
            run: &r as *const Run,
            qmm6: dummy_pipe(&r),
            gather64: dummy_pipe(&r),
            gather32: dummy_pipe(&r),
            qmm6_128: dummy_pipe(&r),
            gather128: dummy_pipe(&r),
            gu64: dummy_pipe(&r),
            gu32: dummy_pipe(&r),
            seg_queue: None,
            last: r.buffer(16).unwrap(),
            fused_gu: true,
            expert_bm: 0,
            mtp_w: None,
            tall_tiles: false,
            router_mm: dummy_pipe(&r),
            attn256: dummy_pipe(&r),
            splitk: dummy_pipe(&r),
            parts_sum: dummy_pipe(&r),
            pl: std::array::from_fn(|_| dummy_pipe(&r)),
            scan8: true,
            scan4: true,
            gdn: dummy_variant(&r),
            gdn_grid: (1, 1, 1),
            gdn_tg: (1, 1, 1),
            sel: None,
            step: PMAX,
            fast_attn: true,
            sattn: dummy_pipe(&r),
            scores_nax: dummy_pipe(&r),
            skip: 0,
            proj: vec![],
            out: vec![],
            wide: None,
            ple_kv: [r.buffer(16).unwrap(), r.buffer(16).unwrap(), r.buffer(16).unwrap()],
            b: buffers(&mut r).unwrap(),
        };
        // an eos-free window: prep's ids match ple_ids' arithmetic
        let toks = [42u32, 43, 44];
        p.prep(&m, &toks, 0, [100, 101]).unwrap();
        let pids = {
            let mut b = p.b.pids.b.clone();
            let at = p.b.pids.off;
            let bytes = b.as_mut_ptr_bytes()[at..at + 16 * MAX_ROWS * 4].to_vec();
            let v: Vec<u32> = bytes
                .chunks(4)
                .take(16 * 3)
                .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            v
        };
        // the same arithmetic ple_ids runs: row 0's mix 126 ^ 505 = 391
        let mixed2 = (42i64 * 3) ^ (101 * 5);
        assert_eq!((mixed2 % 97 + 1000) as u32, pids[0]);
        // row 2: the window slid one
        let mixed_row2 = (44i64 * 3) ^ (43 * 5);
        assert_eq!((mixed_row2 % 97 + 1000) as u32, pids[2 * 16]);
        // an eos in the tokens restarts the segment: the next row's sh[2]
        // is eos (no seq[at-2] across it)
        let toks_eos = [42u32, 5, 43];
        p.prep(&m, &toks_eos, 0, [100, 101]).unwrap();
        let pids2 = {
            let mut b = p.b.pids.b.clone();
            let at = p.b.pids.off;
            let bytes = b.as_mut_ptr_bytes()[at..at + 16 * MAX_ROWS * 4].to_vec();
            let v: Vec<u32> = bytes
                .chunks(4)
                .take(16 * 3)
                .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            v
        };
        // row 2: at = 4, last_eos = 3, in_seg = 4 - 4 = 0: sh = [43, eos,
        // eos] — and eos rides the mix like any token: ng=2 mixes
        // 43*3 ^ 5*5 = 129 ^ 25 = 152
        let row2 = (43i64 * 3) ^ (5 * 5);
        assert_eq!(152, row2);
        assert_eq!((row2 % 97 + 1000) as u32, pids2[2 * 16]);
    }

    const MAX_ROWS: usize = 8192;

    /// A trivial pipeline stands in where the arithmetic tests never
    /// dispatch.
    fn dummy_pipe(r: &Run) -> Pipeline {
        use tensorfold_metal::library::{CompileOptions, Library};
        let lib = Library::from_source(
            r.device(),
            "#include <metal_stdlib>\nusing namespace metal;\nkernel void fz_noop3(device float* x [[buffer(0)]]) {}\n",
            CompileOptions::mlx(),
        )
        .unwrap();
        lib.pipeline(r.device(), "fz_noop3", false).unwrap()
    }

    fn dummy_variant(r: &Run) -> std::rc::Rc<crate::replay::Variant> {
        std::rc::Rc::new(crate::replay::Variant {
            inputs: vec![], outputs: vec![], meta: vec![],
            pipe: dummy_pipe(r), file: String::new(), name: "fz_noop3".into(), text: String::new(),
        })
    }
}
