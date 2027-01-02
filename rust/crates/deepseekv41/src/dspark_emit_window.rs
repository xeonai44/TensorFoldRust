//! DSpark's drafting pass (row mode, one or several slots) as host call lists:
//! the full emitter port of `zig/src/families/deepseek_v41/dspark_emit.zig`,
//! over [`crate::block_window::Emitter`].
//!
//! Nothing here launches a kernel: `emitIngest*`, `emitPass` and
//! `emitPassSlots` compute the ordered owned calls (names, grids, arguments,
//! stream/defer marks) the drafter would issue. Owned [`OCall`]/[`OArg`]
//! mirrors replace upstream's arena slices.

use crate::block::{Options, Widths, dec};
use crate::block_calls::{Begin, Dt};
use crate::block_wide::{self, CUDA_ROWS, Mode as SiteMode};
use crate::block_window::{
    Emitter, OArg, OCall, ORole, WindowError, dense_plan, dense_strides, hold_deferred_owned,
};
use crate::config::Config;
use crate::dspark_layout::{Layout, Slots, Statics, blocks, ring_rows};

use crate::block_prefill_window::{eb, ef, ei};

fn cdiv(a: i64, b: i64) -> i64 {
    (a + b - 1).div_euclid(b)
}

struct Ds<'a, 'e> {
    e: &'e mut Emitter<'a>,
    st: Statics,
    sl: Slots<'e>,
}

impl<'a, 'e> Ds<'a, 'e> {
    fn cfg(&self) -> &Config {
        self.e.cfg
    }

    fn i64s(&self, at: i64, shape: &[i64]) -> Result<OArg, WindowError> {
        self.e.view(
            ORole::Buf("w.ds.i64".to_owned()),
            Dt::I64,
            shape,
            &[1],
            8 * at,
        )
    }

    fn i32s(&self, at: i64, shape: &[i64], stride: &[i64]) -> Result<OArg, WindowError> {
        self.e.view(
            ORole::Buf("w.ds.i32".to_owned()),
            Dt::I32,
            shape,
            stride,
            4 * at,
        )
    }

    fn ring(&self, layer: u32, one: bool) -> Result<[OArg; 2], WindowError> {
        let r = ring_rows(self.cfg());
        if one && self.sl.ring_slots > 1 {
            let v = format!("s.L{layer}.ring.v");
            let s = format!("s.L{layer}.ring.s");
            return Ok([
                self.e.view(
                    ORole::Buf(v),
                    Dt::U8,
                    &[r, 576],
                    &[576, 1],
                    self.sl.slot * r * 576,
                )?,
                self.e.view(
                    ORole::Buf(s),
                    Dt::U8,
                    &[r, 8],
                    &[8, 1],
                    self.sl.slot * r * 8,
                )?,
            ]);
        }
        let rr = self.sl.ring_slots * r;
        Ok([
            self.e
                .buf(format!("s.L{layer}.ring.v"), Dt::U8, &[rr, 576])?,
            self.e.buf(format!("s.L{layer}.ring.s"), Dt::U8, &[rr, 8])?,
        ])
    }

    fn rms(&mut self, x: &OArg, w: &OArg, out: &OArg, k: i64) -> Result<(), WindowError> {
        let eps = dec(self.cfg().eps);
        self.e.triton(
            "_rms",
            [self.e.n, 1, 1],
            vec![
                ("X", x.clone()),
                ("x_rs", ei(k)),
                ("W", w.clone()),
                ("OUT", out.clone()),
                ("o_rs", ei(k)),
                ("K", ei(k)),
                ("inv_k", ef(1.0 / k as f64)),
                ("eps", ef(eps)),
                ("BK", ei(512)),
                ("HAS_W", eb(true)),
                ("NARROW", eb(true)),
                ("PDL", eb(false)),
            ],
        )
    }

    fn store(&mut self, lat: &OArg, layer: u32, rows: bool) -> Result<(), WindowError> {
        let r = self.ring(layer, !rows)?;
        let n = self.e.n;
        let cs = self.e.rope_table()?;
        let pos = if rows {
            self.i64s(self.st.positions(), &[n])?
        } else {
            self.e.buf("w.ds.pos".to_owned(), Dt::I32, &[1])?
        };
        let sl = if rows {
            self.i64s(self.st.write_rows(), &[n])?
        } else {
            OArg::None
        };
        self.e.triton(
            "_kv_store",
            [n, 1, 1],
            vec![
                ("LAT", lat.clone()),
                ("l_stride", ei(i64::from(self.cfg().head_dim))),
                ("CS", cs),
                ("cs_stride", ei(64)),
                ("V", r[0].clone()),
                ("S", r[1].clone()),
                ("v_stride", ei(576)),
                ("s_stride", ei(8)),
                ("POS", pos),
                ("RATIO", ei(0)),
                ("RING", ei(ring_rows(self.cfg()))),
                ("PT", OArg::None),
                ("PSH", ei(0)),
                ("SL", sl),
                ("PTS", ei(0)),
                ("ROWS", eb(rows)),
                ("PDL", eb(false)),
            ],
        )
    }

    fn norm_store(&mut self, kv: &OArg, layer: u32, rows: bool) -> Result<(), WindowError> {
        let r = self.ring(layer, !rows)?;
        let hd = i64::from(self.cfg().head_dim);
        let w = self
            .e
            .weight(format!("L{layer}.attn.kv_norm"), Dt::F32, &[hd])?;
        let pos = if rows {
            self.i64s(self.st.positions(), &[self.e.n])?
        } else {
            self.e.buf("w.ds.pos".to_owned(), Dt::I32, &[1])?
        };
        let sl = if rows {
            self.i64s(self.st.write_rows(), &[self.e.n])?
        } else {
            OArg::None
        };
        self.e
            .norm_store(kv, &w, &r[0], &r[1], &pos, &sl, ring_rows(self.cfg()), rows)
    }

    fn main_proj(&mut self, x: &OArg, y: &OArg) -> Result<(), WindowError> {
        let w = "dspark.main_proj";
        let d = i64::from(self.cfg().hidden);
        let k = self.cfg().dspark_targets.items().len() as i64 * d;
        let k2 = i64::from(self.e.w.k2(w).map_err(|_| WindowError::NoWidth)?);
        let xh = self.e.buf(format!("L.{w}.xh"), Dt::F16, &[self.e.n, k])?;
        let suh = self.e.weight(format!("{w}.suh"), Dt::F16, &[k])?;
        self.e.ext(
            "tensorfold_exl3_linear_v4.rot_in",
            vec![x.clone(), suh, xh.clone()],
        )?;
        let pl = dense_plan(k as usize, d as usize);
        let st = dense_strides(k as usize, k2 as u32);
        let sk = pl[0] as i64;
        let t = self.e.strips(w, k, d)?;
        let svh = self.e.weight(format!("{w}.svh"), Dt::F16, &[d])?;
        let z = if sk > 1 {
            self.e
                .buf("L.ds.z".to_owned(), Dt::F32, &[sk * self.e.n * d])?
        } else {
            OArg::None
        };
        let cnt = self
            .e
            .buf(format!("L.{w}.cnt"), Dt::I32, &[8 * (d / 128)])?;
        self.e.ext(
            "tensorfold_exl3_linear_v4.linear",
            vec![
                xh,
                t,
                ei(st[0]),
                ei(st[1]),
                svh,
                OArg::None,
                y.clone(),
                z,
                cnt,
                ei(k2),
                ei(2),
                ei(sk),
                ei(pl[1] as i64),
            ],
        )
    }

    fn ingest(&mut self, skip: i64) -> Result<(), WindowError> {
        self.ingest_proj(skip)?;
        self.ingest_blocks(0)
    }

    fn ingest_proj(&mut self, skip: i64) -> Result<(), WindowError> {
        let d = i64::from(self.cfg().hidden);
        let t = self.cfg().dspark_targets.items().len() as i64 * d;
        let taps = self.e.view(
            ORole::Buf(self.sl.taps_role.to_owned()),
            Dt::Bf16,
            &[self.e.n, t],
            &[t, 1],
            skip * t * 2,
        )?;
        let mp = self.e.buf("L.ds.mp".to_owned(), Dt::Bf16, &[self.e.n, d])?;
        let mx = self.e.buf("w.ds.mx".to_owned(), Dt::Bf16, &[self.e.n, d])?;
        self.main_proj(&taps, &mp)?;
        let w = self
            .e
            .weight("dspark.main_norm".to_owned(), Dt::F32, &[d])?;
        self.rms(&mp, &w, &mx, d)
    }

    fn ingest_blocks(&mut self, mx_row: i64) -> Result<(), WindowError> {
        let d = i64::from(self.cfg().hidden);
        let hd = i64::from(self.cfg().head_dim);
        let mx = self.e.view(
            ORole::Buf("w.ds.mx".to_owned()),
            Dt::Bf16,
            &[self.e.n, d],
            &[d, 1],
            mx_row * d * 2,
        )?;
        let mut bs = [0u32; 8];
        let ls: Vec<u32> = blocks(self.cfg(), &mut bs).to_vec();
        for (i, &layer) in ls.iter().enumerate() {
            if i > 0 {
                self.e.begin = Begin::Layer;
            }
            self.e.layer_ratio = 0;
            let kv = self.e.buf("L.kv".to_owned(), Dt::Bf16, &[self.e.n, hd])?;
            let kvn = self.e.buf("L.kvn".to_owned(), Dt::Bf16, &[self.e.n, hd])?;
            let p = crate::block_window::Proj {
                w: format!("L{layer}.attn.wkv"),
                x: mx.clone(),
                y: kv.clone(),
                col: 0,
                k: d as usize,
                n: hd as usize,
            };
            self.e.fused("x", &[p])?;
            if self.e.kv_norm_store_on() {
                self.norm_store(&kv, layer, false)?;
            } else {
                let w = self
                    .e
                    .weight(format!("L{layer}.attn.kv_norm"), Dt::F32, &[hd])?;
                self.rms(&kv, &w, &kvn, hd)?;
                self.store(&kvn, layer, false)?;
            }
        }
        Ok(())
    }

    fn coefs(&self, set: u8) -> Result<[OArg; 3], WindowError> {
        Ok([
            self.e
                .buf(format!("w.c{set}.pre"), Dt::F32, &[self.e.n, 4])?,
            self.e
                .buf(format!("w.c{set}.post"), Dt::F32, &[self.e.n, 4])?,
            self.e
                .buf(format!("w.c{set}.comb"), Dt::F32, &[self.e.n, 16])?,
        ])
    }

    fn site(&mut self, layer: u32, which: &str, recv: &str) -> Result<(), WindowError> {
        self.e.await_coefs();
        if block_wide::pf_on(self.e.n, SiteMode::Boundary, self.e.o.mhc_pf_rows) {
            return self
                .e
                .wide_mhc_norm(Some(layer), which, SiteMode::Boundary, true, None, None);
        }
        let n = self.e.n;
        let d = i64::from(self.cfg().hidden);
        let world = i64::from(self.e.o.world);
        let x = self.e.streams()?;
        let prev = self.coefs(self.e.coef)?;
        let next = self.coefs(1 - self.e.coef)?;
        let part = self
            .e
            .buf("L.mhc.part".to_owned(), Dt::F32, &[n, 4, 40, 32])?;
        let c = self.e.buf("L.mhc.c".to_owned(), Dt::Bf16, &[n, d])?;
        let hm = i64::from(self.cfg().hc_mult);
        let g = self
            .e
            .buf(format!("w.recv.{recv}"), Dt::Bf16, &[world, n, d])?;
        let fnw = self.e.buf(
            format!("s.L{layer}.{which}.fn16"),
            Dt::Bf16,
            &[6 * hm, hm * d],
        )?;
        self.e.triton(
            "_site",
            [cdiv(n, 16), 40, 1],
            vec![
                ("X", x.clone()),
                ("x_stride", ei(hm * d)),
                ("XOUT", x.clone()),
                ("G", g),
                ("g_rank", ei(n * d)),
                ("POST", prev[1].clone()),
                ("COMB", prev[2].clone()),
                ("PRE", prev[0].clone()),
                ("FN", fnw),
                ("PART", part.clone()),
                ("C", c.clone()),
                ("TAP", x),
                ("tap_stride", ei(0)),
                ("R", ei(n)),
                ("D", ei(d)),
                ("NB", ei(40)),
                ("BM", ei(16)),
                ("BK", ei(16)),
                ("WORLD", ei(world)),
                ("POST_ON", eb(true)),
                ("COLLAPSE", ei(2)),
                ("MIX", eb(true)),
                ("TAP_ON", eb(false)),
                ("SPLIT", eb(false)),
            ],
        )?;
        let norm = if which == "hc_attn" {
            "attn_norm"
        } else {
            "ffn_norm"
        };
        let base = self
            .e
            .weight(format!("L{layer}.{which}.base"), Dt::F32, &[6 * hm])?;
        let scale = self
            .e
            .weight(format!("L{layer}.{which}.scale"), Dt::F32, &[3])?;
        let nw = self.e.weight(format!("L{layer}.{norm}"), Dt::F32, &[d])?;
        let out = self.e.buf("w.out".to_owned(), Dt::Bf16, &[n, d])?;
        self.e.triton(
            "_finish_k",
            [n, 1, 1],
            vec![
                ("PART", part),
                ("BASE", base),
                ("SCALE", scale),
                ("PRE", next[0].clone()),
                ("POST", next[1].clone()),
                ("COMB", next[2].clone()),
                ("C", c),
                ("NW", nw),
                ("OUT", out),
                ("eps", ef(dec(self.cfg().eps))),
                ("hc_eps", ef(dec(self.cfg().hc_eps))),
                ("post_alpha", ef(dec(self.cfg().hc_post_alpha))),
                ("D", ei(d)),
                ("NB", ei(40)),
                ("ITERS", ei(i64::from(self.cfg().hc_sinkhorn_iters))),
                ("COEF", eb(true)),
                ("BLOCK", ei(1024)),
                ("UNROLL", eb(true)),
                ("NORM_FIRST", eb(true)),
            ],
        )?;
        self.e.coef = 1 - self.e.coef;
        Ok(())
    }

    fn attention(&mut self, layer: u32) -> Result<(), WindowError> {
        let n = self.e.n;
        let d = i64::from(self.cfg().hidden);
        let h = i64::from(self.e.rank_heads()?);
        let hd = i64::from(self.cfg().head_dim);
        let ql = i64::from(self.cfg().q_lora);
        let x = self.e.buf("w.out".to_owned(), Dt::Bf16, &[n, d])?;
        let qa = self.e.buf("L.qa".to_owned(), Dt::Bf16, &[n, ql])?;
        let kv = self.e.buf("L.kv".to_owned(), Dt::Bf16, &[n, hd])?;
        let px = crate::block_window::Proj {
            w: format!("L{layer}.attn.wq_a"),
            x: x.clone(),
            y: qa.clone(),
            col: 0,
            k: d as usize,
            n: ql as usize,
        };
        let pv = crate::block_window::Proj {
            w: format!("L{layer}.attn.wkv"),
            x,
            y: kv.clone(),
            col: 0,
            k: d as usize,
            n: hd as usize,
        };
        self.e.fused("x", &[px, pv])?;
        let qn = self.e.buf("L.qn".to_owned(), Dt::Bf16, &[n, ql])?;
        let kvn = self.e.buf("L.kvn".to_owned(), Dt::Bf16, &[n, hd])?;
        let wn = self
            .e
            .weight(format!("L{layer}.attn.q_norm"), Dt::F32, &[ql])?;
        self.rms(&qa, &wn, &qn, ql)?;
        if !self.e.kv_norm_store_on() {
            let wv = self
                .e
                .weight(format!("L{layer}.attn.kv_norm"), Dt::F32, &[hd])?;
            self.rms(&kv, &wv, &kvn, hd)?;
        }
        let q = self.e.buf("L.q".to_owned(), Dt::Bf16, &[n, h * hd])?;
        let pq = crate::block_window::Proj {
            w: format!("L{layer}.attn.wq_b"),
            x: qn,
            y: q.clone(),
            col: 0,
            k: ql as usize,
            n: (h * hd) as usize,
        };
        self.e.fused("q", &[pq])?;
        let qf = self.e.buf("L.qf".to_owned(), Dt::F32, &[n, h, hd])?;
        self.e.glue("widen", vec![q, qf.clone()])?;
        let qr = self.e.buf("L.qr".to_owned(), Dt::Bf16, &[n, h, hd])?;
        let cs = self.e.rope_table()?;
        let pos = self.i64s(self.st.positions(), &[n])?;
        self.e.triton(
            "_rope",
            [n, h / 4, 1],
            vec![
                ("X", qf),
                ("x_rs", ei(h * hd)),
                ("x_hs", ei(hd)),
                ("OUT", qr.clone()),
                ("o_rs", ei(h * hd)),
                ("o_hs", ei(hd)),
                ("CS", cs),
                ("cs_rs", ei(64)),
                ("POS", pos),
                ("H", ei(h)),
                ("NOPE", ei(hd - 64)),
                ("NB", ei(64)),
                ("HALF", ei(32)),
                ("BH", ei(4)),
                ("INV", eb(false)),
                ("COPY", eb(true)),
                ("PDL", eb(false)),
            ],
        )?;
        if self.e.kv_norm_store_on() {
            self.norm_store(&kv, layer, true)?;
        } else {
            self.store(&kvn, layer, true)?;
        }
        let r = self.ring(layer, false)?;
        let w = i64::from(self.cfg().window);
        let rows_scr = n * 5 * crate::kernels_shapes::attn::scratch_heads(h);
        let o = self.e.buf("L.o".to_owned(), Dt::Bf16, &[n, h, hd])?;
        let tokens = self.i32s(self.st.tokens(), &[n, w], &[w, 1])?;
        let counts = self.i32s(self.st.counts(), &[n], &[1])?;
        let lo = self.i32s(self.st.lo(), &[n], &[1])?;
        let hi = self.i32s(self.st.hi(), &[n], &[1])?;
        let positions = self.i64s(self.st.positions(), &[n])?;
        let read_rows = self.i64s(self.st.read_rows(), &[n])?;
        let empty_i32 = self.e.empty(Dt::I32)?;
        let sink = self
            .e
            .weight(format!("L{layer}.attn.sink"), Dt::F32, &[h])?;
        let cs2 = self.e.rope_table()?;
        let po = self
            .e
            .buf("s.attn.po".to_owned(), Dt::F32, &[rows_scr * 512])?;
        let pm = self.e.buf("s.attn.pm".to_owned(), Dt::F32, &[rows_scr])?;
        let pl = self.e.buf("s.attn.pl".to_owned(), Dt::F32, &[rows_scr])?;
        let ticket = self
            .e
            .buf("s.attn.ticket".to_owned(), Dt::I32, &[self.e.ticket_len()])?;
        self.e.ext(
            "tf_dsv41_attn_cuda_v1.attn",
            vec![
                qr,
                r[0].clone(),
                r[1].clone(),
                tokens,
                counts,
                r[0].clone(),
                r[1].clone(),
                lo,
                hi,
                positions,
                read_rows,
                empty_i32,
                sink,
                cs2,
                po,
                pm,
                pl,
                o.clone(),
                ticket,
                ei(ring_rows(self.cfg())),
                ei(0),
                ei(0),
                ei(4),
            ],
        )?;
        if self.e.o.r1 {
            let split = if n <= 2 { 4 } else { 1 };
            self.e.append_last(vec![ei(split), ei(0)])?;
        } else if self.e.o.r1_sig {
            self.e.append_last(vec![ei(0), ei(0)])?;
        }
        let g = self.e.rank_groups()? as usize;
        let gk = (h * hd) / g as i64;
        let ol = i64::from(self.cfg().o_lora);
        let oa = self
            .e
            .buf("L.oa".to_owned(), Dt::Bf16, &[n, g as i64 * ol])?;
        let mut po_list = Vec::with_capacity(g);
        let ot = o.tensor().ok_or(WindowError::Unsupported)?;
        for i in 0..g {
            let xin = self.e.view(
                ot.role.clone(),
                Dt::Bf16,
                &[n, gk],
                &[h * hd, 1],
                i as i64 * gk * 2,
            )?;
            po_list.push(crate::block_window::Proj {
                w: format!("L{layer}.attn.wo_a.{i}"),
                x: xin,
                y: oa.clone(),
                col: i * ol as usize,
                k: gk as usize,
                n: ol as usize,
            });
        }
        self.e.fused("o", &po_list)?;
        let part = self.e.buf("L.part".to_owned(), Dt::F32, &[n, d])?;
        let wob = crate::block_window::Proj {
            w: format!("L{layer}.attn.wo_b"),
            x: oa,
            y: part,
            col: 0,
            k: g * ol as usize,
            n: d as usize,
        };
        self.e.fused("wo_b", &[wob])
    }

    fn final_pass(&mut self) -> Result<(), WindowError> {
        let n = self.e.n;
        if n > CUDA_ROWS {
            return self.e.wide_mhc_norm(
                None,
                "",
                SiteMode::Final,
                false,
                None,
                Some("dspark.norm"),
            );
        }
        let d = i64::from(self.cfg().hidden);
        let f0 = self.e.empty(Dt::F32)?;
        let b0 = self.e.empty(Dt::Bf16)?;
        let x = self.e.streams()?;
        let prev = self.coefs(self.e.coef)?;
        self.e.await_coefs();
        let world = i64::from(self.e.o.world);
        let recv = self
            .e
            .buf("w.recv.moe".to_owned(), Dt::Bf16, &[world, n, d])?;
        let part = self
            .e
            .buf("L.mhc.part".to_owned(), Dt::F32, &[n, 4, 40, 32])?;
        let c = self.e.buf("L.mhc.c".to_owned(), Dt::Bf16, &[n, d])?;
        let norm = self.e.weight("dspark.norm".to_owned(), Dt::F32, &[d])?;
        let out = self.e.buf("w.out".to_owned(), Dt::Bf16, &[n, d])?;
        let cnt = self.e.buf("w.mhc.cnt".to_owned(), Dt::I32, &[4])?;
        self.e.ext(
            "tf_dsv41_mhc_cuda_v1.run",
            vec![
                x.clone(),
                x,
                recv,
                prev[1].clone(),
                prev[2].clone(),
                prev[0].clone(),
                b0.clone(),
                f0.clone(),
                f0.clone(),
                part,
                c,
                b0,
                norm,
                out,
                f0.clone(),
                f0.clone(),
                f0,
                cnt,
                ei(n),
                ei(SiteMode::Final.backing()),
                ef(dec(self.cfg().eps)),
                ef(dec(self.cfg().hc_eps)),
                ef(dec(self.cfg().hc_post_alpha)),
                ei(i64::from(self.cfg().hc_sinkhorn_iters)),
            ],
        )?;
        if self.e.o.r1 {
            let spin = self.e.o.mhc_spin;
            self.e.append_last(vec![ei(spin), ei(0)])?;
        } else if self.e.o.r1_sig {
            self.e.append_last(vec![ei(-1), ei(0)])?;
        }
        Ok(())
    }

    fn pass(&mut self) -> Result<(), WindowError> {
        let d = i64::from(self.cfg().hidden);
        let n = self.e.n;
        let world = i64::from(self.e.o.world);
        let streams = self.e.streams()?;
        let recv = self
            .e
            .buf("w.recv.moe".to_owned(), Dt::Bf16, &[world, n, d])?;
        let ids = self.i64s(self.st.ids(), &[n])?;
        self.e.glue("ds_embed", vec![streams, recv, ids])?;
        let mut bs = [0u32; 8];
        let ls: Vec<u32> = blocks(self.cfg(), &mut bs).to_vec();
        for (i, &layer) in ls.iter().enumerate() {
            if i > 0 {
                self.e.begin = Begin::Layer;
            }
            self.e.layer_ratio = 0;
            if i == 0 {
                self.e.mhc(Some(layer), "hc_attn", SiteMode::Site1)?;
            } else {
                self.site(layer, "hc_attn", "moe")?;
            }
            self.attention(layer)?;
            let part = self.e.buf("L.part".to_owned(), Dt::F32, &[n, d])?;
            let recv_attn = self
                .e
                .buf("w.recv.attn".to_owned(), Dt::Bf16, &[world, n, d])?;
            self.e.glue("exchange_f32", vec![part, recv_attn])?;
            self.site(layer, "hc_ffn", "attn")?;
            self.e.moe(layer)?;
            let moe = self.e.buf("L.moe".to_owned(), Dt::F32, &[n, d])?;
            let recv_moe = self
                .e
                .buf("w.recv.moe".to_owned(), Dt::Bf16, &[world, n, d])?;
            self.e.glue("exchange_f32", vec![moe, recv_moe])?;
        }
        self.final_pass()?;
        let v = crate::partition::share(
            self.cfg().vocab,
            self.e.o.rank as usize,
            self.e.o.world as usize,
        )
        .map_err(|_| WindowError::InvalidBlock)?
        .len as i64;
        let logits = self.e.buf("w.ds.logits".to_owned(), Dt::F32, &[n, v])?;
        let out = self.e.buf("w.out".to_owned(), Dt::Bf16, &[n, d])?;
        self.e.upstream("head", out, d, v, logits.clone())?;
        let c = self.e.buf("L.mhc.c".to_owned(), Dt::Bf16, &[n, d])?;
        self.e.glue("ds_out", vec![logits, c])
    }
}

fn emit_ingest_proj(
    cfg: &Config,
    w: &Widths,
    o: Options,
    n: i64,
    skip: i64,
    taps_role: &str,
) -> Result<Vec<OCall>, WindowError> {
    let mut e = Emitter::new(cfg, w, o, n, 0);
    let mut d = Ds {
        e: &mut e,
        st: Statics {
            n,
            window: i64::from(cfg.window),
            lay: None,
        },
        sl: Slots {
            ring_slots: 1,
            slot: 0,
            taps_role,
        },
    };
    d.ingest_proj(skip)?;
    Ok(e.out)
}

fn emit_ingest_blocks(
    cfg: &Config,
    w: &Widths,
    o: Options,
    n: i64,
    mx_row: i64,
    sl: Slots<'_>,
) -> Result<Vec<OCall>, WindowError> {
    let mut e = Emitter::new(cfg, w, o, n, 0);
    e.begin = Begin::None;
    let mut d = Ds {
        e: &mut e,
        st: Statics {
            n,
            window: i64::from(cfg.window),
            lay: None,
        },
        sl,
    };
    d.ingest_blocks(mx_row)?;
    Ok(e.out)
}

fn emit_ingest_at(
    cfg: &Config,
    w: &Widths,
    o: Options,
    n: i64,
    skip: i64,
    sl: Slots<'_>,
) -> Result<Vec<OCall>, WindowError> {
    let mut e = Emitter::new(cfg, w, o, n, 0);
    let mut d = Ds {
        e: &mut e,
        st: Statics {
            n,
            window: i64::from(cfg.window),
            lay: None,
        },
        sl,
    };
    d.ingest(skip)?;
    Ok(e.out)
}

/// An ingest of `n` rows from row `skip` of `"w.taps"`
/// (`dspark_emit.zig:357  emitIngest`).
pub fn emit_ingest(
    cfg: &Config,
    w: &Widths,
    o: Options,
    n: i64,
    skip: i64,
) -> Result<Vec<OCall>, WindowError> {
    emit_ingest_at(
        cfg,
        w,
        o,
        n,
        skip,
        Slots {
            ring_slots: 1,
            slot: 0,
            taps_role: "w.taps",
        },
    )
}

/// TF_DSV41_DRAFT_BATCH_PROJ: main_proj + main_norm of `n` taps rows in one
/// call (`dspark_emit.zig:364  emitIngestProj`).
pub fn emit_ingest_proj_pub(
    cfg: &Config,
    w: &Widths,
    o: Options,
    n: i64,
    skip: i64,
    taps_role: &str,
) -> Result<Vec<OCall>, WindowError> {
    emit_ingest_proj(cfg, w, o, n, skip, taps_role)
}

/// The rest of a slot's ingest after emitIngestProj (`dspark_emit.zig:373  emitIngestBlocks`).
pub fn emit_ingest_blocks_pub(
    cfg: &Config,
    w: &Widths,
    o: Options,
    n: i64,
    mx_row: i64,
    sl: Slots<'_>,
) -> Result<Vec<OCall>, WindowError> {
    emit_ingest_blocks(cfg, w, o, n, mx_row, sl)
}

/// An ingest of `n` rows from row `skip` of `sl.taps_role` into slot `sl.slot`'s
/// rings (`dspark_emit.zig:382  emitIngestAt`).
pub fn emit_ingest_at_pub(
    cfg: &Config,
    w: &Widths,
    o: Options,
    n: i64,
    skip: i64,
    sl: Slots<'_>,
) -> Result<Vec<OCall>, WindowError> {
    emit_ingest_at(cfg, w, o, n, skip, sl)
}

/// A pass of `n` rows (`dspark_emit.zig:440  emitPass`).
pub fn emit_pass(cfg: &Config, w: &Widths, o: Options, n: i64) -> Result<Vec<OCall>, WindowError> {
    let mut e = Emitter::new(cfg, w, o, n, 0);
    {
        let mut d = Ds {
            e: &mut e,
            st: Statics {
                n,
                window: i64::from(cfg.window),
                lay: None,
            },
            sl: Slots::default(),
        };
        d.pass()?;
    }
    if o.holds_deferred(e.n) {
        hold_deferred_owned(&mut e.out);
    }
    Ok(e.out)
}

/// A pass over `slots` slots of `n` rows each (`dspark_emit.zig:449  emitPassSlots`).
pub fn emit_pass_slots(
    cfg: &Config,
    w: &Widths,
    o: Options,
    n: i64,
    slots: i64,
    ring_slots: i64,
) -> Result<Vec<OCall>, WindowError> {
    let mut e = Emitter::new(cfg, w, o, slots * n, 0);
    {
        let mut d = Ds {
            e: &mut e,
            st: Statics {
                n,
                window: i64::from(cfg.window),
                lay: Some(Layout::of(slots, n, i64::from(cfg.window))),
            },
            sl: Slots {
                ring_slots,
                slot: 0,
                taps_role: "w.taps",
            },
        };
        d.pass()?;
    }
    if o.holds_deferred(e.n) {
        hold_deferred_owned(&mut e.out);
    }
    Ok(e.out)
}

pub use crate::metal_dspark_host::{CHAIN_CH, CHAIN_KP, CHAIN_RB, chain_roles};

fn gcd(mut a: i64, mut b: i64) -> i64 {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a.abs()
}

/// TF_DSV41_DRAFT_CHAIN: the `_chain` kernel over `slots` slots of `n` rows,
/// `c` candidates a row, optional conf head (`dspark_emit.zig:399  emitChain`).
///
/// # Errors
/// [`WindowError::CandidateWidth`] when `c > chain_kp`; tensor admission
/// errors from the emitter helpers otherwise.
pub fn emit_chain(
    cfg: &Config,
    w: &Widths,
    o: Options,
    n: i64,
    slots: i64,
    c: i64,
    conf: bool,
) -> Result<Vec<OCall>, WindowError> {
    if c > CHAIN_KP {
        return Err(WindowError::CandidateWidth);
    }
    let mut e = Emitter::new(cfg, w, o, slots * n, 0);
    let s = slots;
    let r = i64::from(cfg.dspark_markov_rank);
    let d = i64::from(cfg.hidden);
    let v = i64::from(cfg.vocab);
    let dim: i64 = if conf { d } else { 1024 };
    let cand = e.buf(chain_roles::CAND.to_owned(), Dt::I32, &[s, n, c])?;
    let cval = e.buf(chain_roles::CVAL.to_owned(), Dt::F32, &[s, n, c])?;
    let hid = if conf {
        e.buf(chain_roles::HID.to_owned(), Dt::Bf16, &[s, n, d])?
    } else {
        cval.clone()
    };
    let cw = if conf {
        e.weight("dspark.conf".to_owned(), Dt::F32, &[d + r])?
    } else {
        cval.clone()
    };
    let cf = if conf {
        e.buf(chain_roles::CONF.to_owned(), Dt::F32, &[s, n])?
    } else {
        cval.clone()
    };
    e.triton(
        "_chain",
        [s, 1, 1],
        vec![
            ("CAND", cand),
            ("CVAL", cval),
            ("c_stride", ei(c)),
            ("n_cand", ei(c)),
            (
                "W1",
                e.weight("dspark.markov.w1".to_owned(), Dt::Bf16, &[v, r])?,
            ),
            (
                "W2",
                e.weight("dspark.markov.w2".to_owned(), Dt::Bf16, &[v, r])?,
            ),
            ("HID", hid),
            ("CW", cw),
            (
                "ANCHOR",
                e.buf(chain_roles::ANCHOR.to_owned(), Dt::I32, &[s])?,
            ),
            (
                "IPAR",
                e.buf(chain_roles::IPAR.to_owned(), Dt::I64, &[s, 4])?,
            ),
            (
                "FPAR",
                e.buf(chain_roles::FPAR.to_owned(), Dt::F32, &[s, 3])?,
            ),
            (
                "DRAFT",
                e.buf(chain_roles::DRAFT.to_owned(), Dt::I32, &[s, n])?,
            ),
            ("CONF", cf),
            (
                "SCR",
                e.buf(chain_roles::SCR.to_owned(), Dt::F64, &[s, 2, CHAIN_KP])?,
            ),
            ("D", ei(dim)),
            ("N", ei(n)),
            ("KP", ei(CHAIN_KP)),
            ("CH", ei(CHAIN_CH)),
            ("R", ei(r)),
            ("RB", ei(CHAIN_RB.min(r).max(16))),
            ("HB", ei(gcd(dim, 1024))),
            ("HAS_CONF", eb(conf)),
        ],
    )?;
    Ok(e.out)
}
