//! Prefill programs as host call lists: the full emitter port of
//! `zig/src/families/deepseek_v41/block_prefill.zig`,
//! `block_prefill_emit.zig`, `block_prefill_mhc.zig`,
//! `block_prefill_attn.zig`, `block_prefill_select.zig`,
//! `block_prefill_moe.zig`, `prefill_heads.zig`'s host emitter halves and
//! `gm2pf.zig`'s call emission, over [`crate::block_window::Emitter`].
//!
//! Nothing here launches a kernel: every function computes the ordered call
//! list (names, grids, arguments, stream/fork/join/defer marks) the prefill
//! forward would issue. Owned [`OCall`]/[`OArg`] mirrors replace upstream's
//! arena slices; `own_role`/`tbo_role` rewrite owned role strings through
//! [`crate::block_prefill::own_role`].

use crate::block::Options;
use crate::block_calls::{Begin, Dt};
use crate::block_prefill::{self, Error as PfError, Form, Part, Span};
use crate::block_window::{Emitter, OArg, OCall, ONamed, ORole, WindowError, dense_strides};
use crate::config::Config;
use crate::gm2pf;
use crate::knob_types::PfDense;
use crate::longpf;
use crate::prefill_heads;

pub use crate::block_prefill::{HAD_SCALE, MHC_BM, PF_ROWS, SPLIT_ROWS, TBO_MIN, WS_LIMIT};

fn cdiv(a: i64, b: i64) -> i64 {
    (a + b - 1).div_euclid(b)
}

pub(crate) fn ei(v: i64) -> OArg {
    OArg::I(v)
}

pub(crate) fn ef(v: f64) -> OArg {
    OArg::F(v)
}

pub(crate) fn eb(v: bool) -> OArg {
    OArg::B(v)
}

fn err(e: PfError) -> WindowError {
    match e {
        PfError::Unsupported => WindowError::Unsupported,
    }
}

fn pf_err(e: crate::block::Error, _em: &Emitter<'_>) -> WindowError {
    match e {
        crate::block::Error::NoWidth => WindowError::NoWidth,
        crate::block::Error::NoInstance => WindowError::Unsupported,
        crate::block::Error::InvalidBlock => WindowError::InvalidBlock,
    }
}

/// Where a matmul's `[m, N]` result goes (`block_prefill.zig:51  Out`).
#[derive(Clone, Debug)]
pub struct Out {
    pub role: ORole,
    pub dt: Dt,
    pub stride: i64,
    pub offset: i64,
}

impl Out {
    fn new(role: ORole, dt: Dt, stride: i64) -> Out {
        Out {
            role,
            dt,
            stride,
            offset: 0,
        }
    }
}

/// Rows `[a, a + rows)` of a row-major `[n, cols]` role
/// (`block_prefill_select.zig:42  rowsOf`).
pub fn rows_of(
    e: &Emitter<'_>,
    x: &OArg,
    dt: Dt,
    a: i64,
    rows: i64,
    cols: i64,
) -> Result<OArg, WindowError> {
    let t = x.tensor().ok_or(WindowError::Unsupported)?;
    let off = t.offset + a * cols * block_prefill::size(dt);
    e.view(t.role.clone(), dt, &[rows, cols], &[cols, 1], off)
}

/// The CED stash glue's tensors (`block_prefill.zig:365  stashArgs`).
pub fn stash_args(e: &Emitter<'_>) -> Result<Vec<OArg>, WindowError> {
    let d = i64::from(e.cfg.hidden);
    let r = i64::from(crate::ced::RING);
    let c = prefill_mhc_coefs(e, e.coef)?;
    let x = e.streams()?;
    let r0 = e.row0;
    Ok(vec![
        rows_of(e, &x, Dt::Bf16, r0, e.n, 4 * d)?,
        rows_of(
            e,
            &e.buf("w.out".to_owned(), Dt::Bf16, &[e.n, d])?,
            Dt::Bf16,
            r0,
            e.n,
            d,
        )?,
        rows_of(e, &c[0], Dt::F32, r0, e.n, 4)?,
        rows_of(e, &c[1], Dt::F32, r0, e.n, 4)?,
        rows_of(e, &c[2], Dt::F32, r0, e.n, 16)?,
        e.buf("s.ced.v".to_owned(), Dt::Bf16, &[r, 4 * d])?,
        e.buf("s.ced.s".to_owned(), Dt::Bf16, &[r, d])?,
        e.buf("s.ced.cp".to_owned(), Dt::F32, &[r, 4])?,
        e.buf("s.ced.cs".to_owned(), Dt::F32, &[r, 4])?,
        e.buf("s.ced.cm".to_owned(), Dt::F32, &[r, 16])?,
    ])
}

fn prefill_mhc_coefs(e: &Emitter<'_>, set: u8) -> Result<[OArg; 3], WindowError> {
    Ok([
        e.buf(format!("w.c{set}.pre"), Dt::F32, &[e.n, 4])?,
        e.buf(format!("w.c{set}.post"), Dt::F32, &[e.n, 4])?,
        e.buf(format!("w.c{set}.comb"), Dt::F32, &[e.n, 16])?,
    ])
}

/// One prefill segment (`block_prefill.zig:55  Seg`).
pub struct Seg<'a> {
    pub e: Emitter<'a>,
    pub staged: bool,
    pub ring: i64,
    pub cand: bool,
    pub short: bool,
    pub part: Part,
    pub multi: Option<Vec<Span>>,
    pub sent_attn: bool,
    pub sent_moe: bool,
    pub pend: i64,
}

impl<'a> Seg<'a> {
    fn new(
        e: Emitter<'a>,
        staged: bool,
        ring: i64,
        part: Part,
        multi: Option<Vec<Span>>,
        short: bool,
    ) -> Seg<'a> {
        Seg {
            e,
            staged,
            ring,
            cand: false,
            short,
            part,
            multi,
            sent_attn: false,
            sent_moe: false,
            pend: 0,
        }
    }

    fn pieces(&self) -> i64 {
        block_prefill::pieces(&self.e.o, self.e.n, self.short)
    }

    fn piece_at(n: i64, k: i64, p: i64) -> [i64; 2] {
        block_prefill::piece_at(n, k, p)
    }

    fn set_ring(&mut self) -> Result<(), WindowError> {
        let w = i64::from(self.e.cfg.window);
        self.staged = self.e.n + w - 1 > 2 * w;
        self.ring = if self.staged {
            block_prefill::stage_rows(&self.e.o, self.e.cfg).map_err(err)?
        } else {
            2 * w
        };
        Ok(())
    }

    fn send_piece(
        &mut self,
        part: &OArg,
        into: &OArg,
        r0: i64,
        rows: i64,
        p: i64,
        k: i64,
    ) -> Result<(), WindowError> {
        let d = i64::from(self.e.cfg.hidden);
        let world = i64::from(self.e.o.world);
        let send = rows_of(&self.e, part, Dt::Bf16, r0, rows, d)?;
        let last = p + 1 == k;
        if last && !self.e.o.pf_overlap_site {
            self.e.br_join = true;
        } else {
            self.e.br_fork = true;
            self.e.br_side = true;
            if self.e.o.pf_overlap_site {
                self.e.br_mark = (p + 1) as u8;
            }
        }
        let tmp = self
            .e
            .buf("L.xrows".to_owned(), Dt::Bf16, &[world, rows, d])?;
        let res = self
            .e
            .glue("exchange_rows", vec![send, into.clone(), ei(r0), tmp]);
        self.e.br_side = false;
        res?;
        if last && self.e.o.pf_overlap_site {
            self.pend = k;
            self.e.br_join = true;
        }
        Ok(())
    }

    fn matmul(
        &mut self,
        w: &str,
        form: Form,
        x: OArg,
        k: i64,
        n: i64,
        y: Out,
    ) -> Result<(), WindowError> {
        let m = self.e.n;
        if self.e.w.plain(w) {
            let yv = self
                .e
                .view(y.role.clone(), y.dt, &[m, n], &[y.stride, 1], y.offset)?;
            let p = crate::block_window::Proj {
                w: w.to_owned(),
                x,
                y: yv,
                col: 0,
                k: k as usize,
                n: n as usize,
            };
            return self.e.plain(&p);
        }
        let k2 = i64::from(self.e.w.k2(w).map_err(|e| pf_err(e, &self.e))?);
        let tw = 4 * k2;
        if n % 128 != 0 || k % 16 != 0 {
            return Err(WindowError::Unsupported);
        }
        let nb = n / 128;
        if let Some(p) = self.e.o.pfd {
            // Safety: `Options.pfd` holds a pointer to a `PfDense` supplied by
            // the caller for the emitter's lifetime, exactly as upstream's
            // `?*const PfDense`.
            let pf = unsafe { &*p };
            if PfDense::eligible(k, n, k2 as u32, form == Form::Lanes) {
                return self.fused(pf, w, form, x, k, n, y);
            }
        }
        let per: i64 = if form == Form::Stored || k * n * 2 <= WS_LIMIT {
            nb
        } else {
            1.max(WS_LIMIT / (k * 2 * 128))
        };
        let st = dense_strides(k as usize, k2 as u32);
        let mut b0: i64 = 0;
        while b0 < nb {
            let b1 = nb.min(b0 + per);
            let c0 = 128 * b0;
            let nc = 128 * (b1 - b0);
            let xh = self.e.buf("s.pf.xh".to_owned(), Dt::F16, &[m, k])?;
            let suh = self.e.weight(format!("{w}.suh"), Dt::F16, &[k])?;
            self.e.ext(
                "tensorfold_exl3_linear_v4.rot_in",
                vec![x.clone(), suh, xh.clone()],
            )?;
            let wq = self.e.buf("s.pf.w".to_owned(), Dt::F16, &[k, nc])?;
            let blk_words = (k / 16) * 8 * tw;
            let words = match form {
                Form::Lanes => self.e.view(
                    ORole::Buf(format!("s.{w}.lanes")),
                    Dt::I32,
                    &[b1 - b0, k / 16, 8, tw],
                    &[blk_words, 8 * tw, tw, 1],
                    b0 * blk_words * 4,
                )?,
                Form::Strips => {
                    if n == 128 {
                        self.e.view(
                            ORole::Weight(format!("{w}.trellis")),
                            Dt::I32,
                            &[1, k / 16, 8, tw],
                            &[8 * tw, 8 * tw, tw, 1],
                            0,
                        )?
                    } else {
                        self.e.view(
                            ORole::Buf(format!("s.{w}.T")),
                            Dt::I32,
                            &[b1 - b0, k / 16, 8, tw],
                            &[blk_words, 8 * tw, tw, 1],
                            b0 * blk_words * 4,
                        )?
                    }
                }
                Form::Stored => self.e.view(
                    ORole::Weight(format!("{w}.trellis")),
                    Dt::I32,
                    &[k / 16, n / 16, tw],
                    &[(n / 16) * tw, tw, 1],
                    0,
                )?,
            };
            let unpack = match form {
                Form::Lanes | Form::Strips => {
                    let mut a = vec![words, wq.clone()];
                    a.extend([ei(st[0]), ei(st[1]), ei(k2)]);
                    if form == Form::Strips {
                        a.push(ei(2));
                    }
                    a
                }
                Form::Stored => vec![
                    words,
                    wq.clone(),
                    ei((n / 16) * tw),
                    ei(8 * tw),
                    ei(k2),
                    ei(2),
                ],
            };
            self.e.ext(
                if form == Form::Lanes {
                    "tf_dsv41_dense3_v1.unpack"
                } else {
                    "tensorfold_exl3_linear_v4.unpack"
                },
                unpack,
            )?;
            let svh = self.e.view(
                ORole::Weight(format!("{w}.svh")),
                Dt::F16,
                &[nc],
                &[1],
                c0 * 2,
            )?;
            let out = self.e.view(
                y.role.clone(),
                y.dt,
                &[m, nc],
                &[y.stride, 1],
                y.offset + c0 * block_prefill::size(y.dt),
            )?;
            let had = self.e.buf("s.pf.had".to_owned(), Dt::Bf16, &[128, 128])?;
            self.e.triton(
                "_gemm",
                [cdiv(m, 128) * (nc / 128), 1, 1],
                vec![
                    ("X", xh),
                    ("W", wq),
                    ("H", had),
                    ("SVH", svh.clone()),
                    ("BIAS", svh),
                    ("OUT", out),
                    ("M", ei(m)),
                    ("o_stride", ei(y.stride)),
                    ("K", ei(k)),
                    ("N", ei(nc)),
                    ("BM", ei(128)),
                    ("BK", ei(32)),
                    ("GROUP", ei(8)),
                    ("HAS_BIAS", eb(false)),
                    ("SCALE", ef(HAD_SCALE)),
                ],
            )?;
            b0 += per;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn fused(
        &mut self,
        p: &PfDense,
        w: &str,
        form: Form,
        x: OArg,
        k: i64,
        n: i64,
        y: Out,
    ) -> Result<(), WindowError> {
        let m = self.e.n;
        let k2 = self.e.w.k2(w).map_err(|e| pf_err(e, &self.e))?;
        let tw = 4 * i64::from(k2);
        let nb = n / 128;
        let blk_words = (k / 16) * 8 * tw;
        let xh = self.e.buf("s.pf.xh".to_owned(), Dt::F16, &[m, k])?;
        let suh = self.e.weight(format!("{w}.suh"), Dt::F16, &[k])?;
        self.e
            .ext("tensorfold_exl3_linear_v4.rot_in", vec![x, suh, xh.clone()])?;
        let st = dense_strides(k as usize, k2);
        let (words, sk, snb) = match form {
            Form::Lanes => (
                self.e.view(
                    ORole::Buf(format!("s.{w}.lanes")),
                    Dt::I32,
                    &[nb, k / 16, 8, tw],
                    &[blk_words, 8 * tw, tw, 1],
                    0,
                )?,
                st[0],
                st[1],
            ),
            Form::Strips => {
                let words = if n == 128 {
                    self.e.view(
                        ORole::Weight(format!("{w}.trellis")),
                        Dt::I32,
                        &[1, k / 16, 8, tw],
                        &[8 * tw, 8 * tw, tw, 1],
                        0,
                    )?
                } else {
                    self.e.view(
                        ORole::Buf(format!("s.{w}.T")),
                        Dt::I32,
                        &[nb, k / 16, 8, tw],
                        &[blk_words, 8 * tw, tw, 1],
                        0,
                    )?
                };
                (words, st[0], st[1])
            }
            Form::Stored => (
                self.e.view(
                    ORole::Weight(format!("{w}.trellis")),
                    Dt::I32,
                    &[k / 16, n / 16, tw],
                    &[(n / 16) * tw, tw, 1],
                    0,
                )?,
                (n / 16) * tw,
                8 * tw,
            ),
        };
        let c = p.pick(k as usize, n as usize, k2, m as usize);
        let svh = self.e.weight(format!("{w}.svh"), Dt::F16, &[n])?;
        let out = self
            .e
            .view(y.role.clone(), y.dt, &[m, n], &[y.stride, 1], y.offset)?;
        self.e.ext(
            "tf_dsv41_pfdense_v1.gemm",
            vec![
                xh,
                words,
                ei(sk),
                ei(snb),
                svh,
                OArg::None,
                out,
                ei(i64::from(k2)),
                eb(form == Form::Lanes),
                ei(i64::from(c[0])),
                ei(i64::from(c[1])),
            ],
        )
    }

    fn proj(
        &mut self,
        w: &str,
        form: Form,
        x: OArg,
        k: i64,
        n: i64,
        y: &OArg,
    ) -> Result<(), WindowError> {
        let t = y.tensor().ok_or(WindowError::Unsupported)?.clone();
        self.matmul(
            w,
            form,
            x,
            k,
            n,
            Out {
                role: t.role,
                dt: t.dt,
                stride: n,
                offset: t.offset,
            },
        )
    }

    fn enter(&mut self, sp: Span, j: usize) -> Result<(), WindowError> {
        self.e.row0 = sp.row0;
        self.e.cnt0 = sp.cnt0;
        self.e.n = sp.n;
        self.e.start = sp.start;
        self.set_ring()?;
        let n = sp.n;
        let pos = prefill_pos(&self.e)?;
        let pos64 = self.e.buf("w.pos64".to_owned(), Dt::I64, &[n])?;
        let lo = self.e.buf("w.lo".to_owned(), Dt::I32, &[n])?;
        self.e.glue(
            "pf_seg",
            vec![ei(j as i64), pos, pos64, lo, eb(self.part == Part::Decoder)],
        )
    }

    fn leave(&mut self, total: i64) -> Result<(), WindowError> {
        let first = self.multi.as_ref().ok_or(WindowError::InvalidBlock)?[0];
        self.e.row0 = 0;
        self.e.cnt0 = 0;
        self.e.n = total;
        self.e.start = first.start;
        self.set_ring()?;
        self.e.glue("pf_seg", vec![ei(-1)])
    }

    fn recv(&self, which: &str) -> Result<OArg, WindowError> {
        let world = i64::from(self.e.o.world);
        let d = i64::from(self.e.cfg.hidden);
        self.e.buf(
            format!("{}.recv.{which}", if self.short { "w" } else { "L" }),
            Dt::Bf16,
            &[world, self.e.n, d],
        )
    }

    fn unpend(&mut self) {
        if self.pend == 0 {
            return;
        }
        self.pend = 0;
        self.e.br_join = false;
        if let Some(c) = self.e.out.last_mut() {
            c.side = false;
            c.fork = false;
            c.mark = 0;
            c.join = true;
        }
    }

    // -- the segment (`block_prefill.zig:296  run`) ---------------------------------
    fn run(&mut self, layers: &[u32], head: bool) -> Result<(), WindowError> {
        let n = self.e.n;
        let d = i64::from(self.e.cfg.hidden);
        let world = i64::from(self.e.o.world);
        if self.part == Part::Decoder && self.multi.is_some() {
            self.e.glue(
                "mpositions",
                vec![self.e.buf("w.mpos64".to_owned(), Dt::I64, &[n])?],
            )?;
            let segs = self.multi.clone().unwrap();
            for (j, sp) in segs.iter().enumerate() {
                self.enter(*sp, j)?;
                let st = stash_args(&self.e)?;
                self.e.glue("ced_load", st)?;
            }
            self.leave(n)?;
        } else if self.part == Part::Decoder {
            let pos = prefill_pos(&self.e)?;
            let pos64 = self.e.buf("w.pos64".to_owned(), Dt::I64, &[n])?;
            let lo = self.e.buf("w.lo".to_owned(), Dt::I32, &[n])?;
            let start = self.e.start;
            self.e.glue("positions", vec![pos, pos64, lo, ei(start)])?;
            let st = stash_args(&self.e)?;
            self.e.glue("ced_load", st)?;
        } else if self.multi.is_some() {
            self.e.glue(
                "mpositions",
                vec![self.e.buf("w.mpos64".to_owned(), Dt::I64, &[n])?],
            )?;
            let streams = self.e.streams()?;
            let recv = self
                .e
                .buf("w.recv.moe".to_owned(), Dt::Bf16, &[world, n, d])?;
            self.e.glue("embed", vec![streams, recv])?;
        } else {
            let pos = prefill_pos(&self.e)?;
            let pos64 = self.e.buf("w.pos64".to_owned(), Dt::I64, &[n])?;
            let lo = self.e.buf("w.lo".to_owned(), Dt::I32, &[n])?;
            self.e.glue("positions", vec![pos, pos64, lo])?;
            let streams = self.e.streams()?;
            let recv = self
                .e
                .buf("w.recv.moe".to_owned(), Dt::Bf16, &[world, n, d])?;
            self.e.glue("embed", vec![streams, recv])?;
        }
        for (i, &layer) in layers.iter().enumerate() {
            if i > 0 {
                self.e.begin = Begin::Layer;
                if let Some(m) = &mut self.e.marks {
                    m.push(self.e.out.len());
                }
            }
            self.e.layer_ratio = self.e.cfg.compress_ratio(layer);
            if self.part == Part::Decoder && i == 0 {
                // entered: the first block's attention site is the stash's
            } else if i == 0 || self.e.cfg.is_engram(layer) {
                if i > 0 {
                    let s = self.e.streams()?;
                    self.post_only(&s)?;
                }
                if self.e.cfg.is_engram(layer) {
                    self.engram_pf(layer)?;
                }
                self.site(
                    layer,
                    "hc_attn",
                    if i == 0 {
                        SiteMode::Site1
                    } else {
                        SiteMode::Site2
                    },
                )?;
            } else {
                self.site(layer, "hc_attn", SiteMode::Boundary)?;
            }
            if self.part == Part::Encoder && i + 1 == layers.len() {
                return self.encoder_end(layer);
            }
            self.attention(layer)?;
            if self.short {
                self.e.prefetch_f(layer)?;
            }
            if !self.sent_attn {
                let part = self.e.buf("L.part".to_owned(), Dt::Bf16, &[n, d])?;
                let recv = self.recv("attn")?;
                self.e.glue("exchange", vec![part, recv])?;
            }
            self.sent_attn = false;
            if let Some(m) = &mut self.e.marks {
                m.push(self.e.out.len());
            }
            self.site(layer, "hc_ffn", SiteMode::Boundary)?;
            self.moe_block(layer)?;
            if self.short && i + 1 < layers.len() {
                self.e.prefetch_x(layers[i + 1])?;
            }
            if !self.sent_moe {
                let moe16 = self.e.buf("L.moe16".to_owned(), Dt::Bf16, &[n, d])?;
                let recv = self.recv("moe")?;
                self.e.glue("exchange", vec![moe16, recv])?;
            }
            self.sent_moe = false;
            if self.e.o.trace {
                let y = self.e.buf("w.trace".to_owned(), Dt::Bf16, &[n, 4 * d])?;
                self.post_only(&y)?;
                self.e.glue("trace", vec![y, ei(i64::from(layer))])?;
            }
        }
        if head {
            self.final_pf()?;
        }
        self.unpend();
        Ok(())
    }
}

/// `prefill_attn.zig:31  pos`.
pub fn prefill_pos(e: &Emitter<'_>) -> Result<OArg, WindowError> {
    e.buf("w.pos".to_owned(), Dt::I32, &[1])
}

// -- block_prefill_mhc.zig ---------------------------------------------------------------------------------------

use crate::block::dec;
use crate::block_wide::Mode as SiteMode;

fn gcd_i64(a: i64, b: i64) -> i64 {
    let (mut x, mut y) = (a.abs(), b.abs());
    while y != 0 {
        let t = x % y;
        x = y;
        y = t;
    }
    x
}

fn tap_of(
    e: &Emitter<'_>,
    layer: u32,
    which: &str,
    mode: SiteMode,
) -> Result<Option<OArg>, WindowError> {
    if !e.o.taps || mode != SiteMode::Boundary || which != "hc_attn" {
        return Ok(None);
    }
    let t = e.cfg.dspark_targets.items();
    let Some(j) = t.iter().position(|&x| x == layer) else {
        return Ok(None);
    };
    let d = i64::from(e.cfg.hidden);
    Ok(Some(e.view(
        ORole::Buf("w.taps".to_owned()),
        Dt::Bf16,
        &[e.n, d],
        &[t.len() as i64 * d, 1],
        j as i64 * d * 2,
    )?))
}

fn gathered(e: &Emitter<'_>, which: &str) -> Result<OArg, WindowError> {
    let d = i64::from(e.cfg.hidden);
    let name = if which == "hc_ffn" {
        "L.recv.attn"
    } else {
        "L.recv.moe"
    };
    e.buf(name.to_owned(), Dt::Bf16, &[i64::from(e.o.world), e.n, d])
}

impl<'a> Seg<'a> {
    fn site(&mut self, layer: u32, which: &str, mode: SiteMode) -> Result<(), WindowError> {
        let pend = self.pend;
        self.pend = 0;
        if self.short {
            return self.e.mhc(Some(layer), which, mode);
        }
        let n = self.e.n;
        if pend > 1 && mode == SiteMode::Boundary && n >= pend * PF_ROWS && n > SPLIT_ROWS {
            return self.site_pieces(layer, which, pend, true);
        }
        if mode == SiteMode::Boundary && self.e.o.mhc_site_rows > 0 && n > self.e.o.mhc_site_rows {
            let k = cdiv(n, self.e.o.mhc_site_rows);
            if n >= k * PF_ROWS {
                return self.site_pieces(layer, which, k, false);
            }
        }
        let d = i64::from(self.e.cfg.hidden);
        let post = mode == SiteMode::Boundary;
        let x = self.e.streams()?;
        let prev = prefill_mhc_coefs(&self.e, self.e.coef)?;
        let next = prefill_mhc_coefs(&self.e, 1 - self.e.coef)?;
        let b0 = self.e.empty(Dt::Bf16)?;
        let f0 = self.e.empty(Dt::F32)?;
        let fnw = self.e.buf(
            format!("s.L{layer}.{which}.fn16"),
            Dt::Bf16,
            &[6 * i64::from(self.e.cfg.hc_mult), 4 * d],
        )?;
        let part = self
            .e
            .buf("L.mhc.part".to_owned(), Dt::F32, &[n, 4, 40, 32])?;
        let c = self.e.buf("L.mhc.c".to_owned(), Dt::Bf16, &[n, d])?;
        let tap = tap_of(&self.e, layer, which, mode)?;
        let spare = post && n <= SPLIT_ROWS && self.part != Part::Decoder;
        let xout = if spare { self.e.spare()? } else { x.clone() };
        if n >= PF_ROWS {
            let g = if post {
                gathered(&self.e, which)?
            } else {
                b0.clone()
            };
            let args = vec![
                x.clone(),
                if post { xout.clone() } else { b0.clone() },
                g,
                if post { prev[1].clone() } else { f0.clone() },
                if post { prev[2].clone() } else { f0.clone() },
                if mode != SiteMode::Site1 {
                    prev[0].clone()
                } else {
                    f0.clone()
                },
                fnw.clone(),
                part.clone(),
                c.clone(),
                tap.clone().unwrap_or_else(|| b0.clone()),
                ei(n),
                ei(mode.backing()),
            ];
            self.e.ext("tf_dsv41_mhc_pf_v1.run", args)?;
        } else {
            let g = if post {
                Some(gathered(&self.e, which)?)
            } else {
                None
            };
            self.site_triton(
                x.clone(),
                if post { Some(xout.clone()) } else { None },
                g,
                prev.clone(),
                if mode != SiteMode::Site1 {
                    Some(prev[0].clone())
                } else {
                    None
                },
                Some(fnw.clone()),
                part.clone(),
                c.clone(),
                tap,
                if mode == SiteMode::Site1 { 1 } else { 2 },
                true,
            )?;
        }
        let norm = if which == "hc_attn" {
            "attn_norm"
        } else {
            "ffn_norm"
        };
        let nw = self.e.weight(format!("L{layer}.{norm}"), Dt::F32, &[d])?;
        self.finish(Some((layer, which)), next, nw, &part, &c, 0)?;
        self.e.coef = 1 - self.e.coef;
        if spare {
            self.e.cur = 1 - self.e.cur;
        }
        Ok(())
    }

    fn site_pieces(
        &mut self,
        layer: u32,
        which: &str,
        k: i64,
        overlapped: bool,
    ) -> Result<(), WindowError> {
        let n = self.e.n;
        let d = i64::from(self.e.cfg.hidden);
        let world = i64::from(self.e.o.world);
        let x = self.e.streams()?;
        let prev = prefill_mhc_coefs(&self.e, self.e.coef)?;
        let next = prefill_mhc_coefs(&self.e, 1 - self.e.coef)?;
        let b0 = self.e.empty(Dt::Bf16)?;
        let fnw = self.e.buf(
            format!("s.L{layer}.{which}.fn16"),
            Dt::Bf16,
            &[6 * i64::from(self.e.cfg.hc_mult), 4 * d],
        )?;
        let part = self
            .e
            .buf("L.mhc.part".to_owned(), Dt::F32, &[n, 4, 40, 32])?;
        let c = self.e.buf("L.mhc.c".to_owned(), Dt::Bf16, &[n, d])?;
        let g = gathered(&self.e, which)?;
        let tap = tap_of(&self.e, layer, which, SiteMode::Boundary)?;
        let norm = if which == "hc_attn" {
            "attn_norm"
        } else {
            "ffn_norm"
        };
        let nw = self.e.weight(format!("L{layer}.{norm}"), Dt::F32, &[d])?;
        if overlapped {
            self.e.br_join = false;
        }
        let mut p: i64 = 0;
        while p < k {
            let r = Self::piece_at(n, k, p);
            let m = r[1] - r[0];
            self.e.n = m;
            if overlapped {
                if p + 1 < k {
                    self.e.br_wait = (p + 1) as u8;
                } else {
                    self.e.br_join = true;
                }
            }
            let xr = rows_of(&self.e, &x, Dt::Bf16, r[0], m, 4 * d)?;
            let nx = [
                rows_of(&self.e, &next[0], Dt::F32, r[0], m, 4)?,
                rows_of(&self.e, &next[1], Dt::F32, r[0], m, 4)?,
                rows_of(&self.e, &next[2], Dt::F32, r[0], m, 16)?,
            ];
            let pr_t = part.tensor().ok_or(WindowError::Unsupported)?;
            let pr = self.e.view(
                pr_t.role.clone(),
                Dt::F32,
                &[m, 4, 40, 32],
                &[4 * 40 * 32, 40 * 32, 32, 1],
                r[0] * 4 * 40 * 32 * 4,
            )?;
            let cr = rows_of(&self.e, &c, Dt::Bf16, r[0], m, d)?;
            let g_t = g.tensor().ok_or(WindowError::Unsupported)?;
            let gv = self.e.view(
                g_t.role.clone(),
                Dt::Bf16,
                &[world, m, d],
                &[n * d, d, 1],
                r[0] * d * 2,
            )?;
            let tapv = match &tap {
                Some(t) => {
                    let tt = t.tensor().ok_or(WindowError::Unsupported)?;
                    self.e.view(
                        tt.role.clone(),
                        Dt::Bf16,
                        &[m, d],
                        &tt.stride,
                        tt.offset + r[0] * tt.stride[0] * 2,
                    )?
                }
                None => b0.clone(),
            };
            self.e.ext(
                "tf_dsv41_mhc_pf_v1.run",
                vec![
                    xr.clone(),
                    xr,
                    gv,
                    rows_of(&self.e, &prev[1], Dt::F32, r[0], m, 4)?,
                    rows_of(&self.e, &prev[2], Dt::F32, r[0], m, 16)?,
                    rows_of(&self.e, &prev[0], Dt::F32, r[0], m, 4)?,
                    fnw.clone(),
                    pr.clone(),
                    cr.clone(),
                    tapv,
                    ei(m),
                    ei(SiteMode::Boundary.backing()),
                ],
            )?;
            self.finish(Some((layer, which)), nx, nw.clone(), &pr, &cr, r[0])?;
            p += 1;
        }
        self.e.n = n;
        self.e.coef = 1 - self.e.coef;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn site_triton(
        &mut self,
        x: OArg,
        xout: Option<OArg>,
        g: Option<OArg>,
        prev: [OArg; 3],
        pre: Option<OArg>,
        fnw: Option<OArg>,
        part: OArg,
        c: OArg,
        tap: Option<OArg>,
        collapse: i64,
        mix: bool,
    ) -> Result<(), WindowError> {
        let n = self.e.n;
        let d = i64::from(self.e.cfg.hidden);
        let post = g.is_some();
        let bm: i64 = if n >= PF_ROWS { MHC_BM } else { 16 };
        let same_role = match (&xout, x.role()) {
            (Some(xo), Some(xr)) => xo.role() == Some(xr),
            _ => false,
        };
        let split = mix && n <= SPLIT_ROWS && !(post && same_role);
        let xo = xout.unwrap_or_else(|| x.clone());
        let gv = g.unwrap_or_else(|| x.clone());
        let post_arg = if post { prev[1].clone() } else { x.clone() };
        let comb_arg = if post { prev[2].clone() } else { x.clone() };
        let pre_arg = pre.unwrap_or_else(|| x.clone());
        let fn_arg = fnw.unwrap_or_else(|| x.clone());
        let tap_arg = tap.clone().unwrap_or_else(|| x.clone());
        let tap_stride = match &tap {
            Some(t) => t.tensor().map_or(0, |tt| tt.stride[0]),
            None => 0,
        };
        self.e.triton(
            "_site",
            [cdiv(n, bm), 40, if split { 4 } else { 1 }],
            vec![
                ("X", x.clone()),
                ("x_stride", ei(4 * d)),
                ("XOUT", xo),
                ("G", gv),
                ("g_rank", ei(if post { n * d } else { 0 })),
                ("POST", post_arg),
                ("COMB", comb_arg),
                ("PRE", pre_arg),
                ("FN", fn_arg),
                ("PART", part),
                ("C", c),
                ("TAP", tap_arg),
                ("tap_stride", ei(tap_stride)),
                ("R", ei(n)),
                ("D", ei(d)),
                ("NB", ei(40)),
                ("BM", ei(bm)),
                ("BK", ei(16)),
                (
                    "WORLD",
                    ei(if post { i64::from(self.e.o.world) } else { 1 }),
                ),
                ("POST_ON", eb(post)),
                ("COLLAPSE", ei(collapse)),
                ("MIX", eb(mix)),
                ("TAP_ON", eb(tap.is_some())),
                ("SPLIT", eb(split)),
            ],
        )
    }

    fn finish(
        &mut self,
        hc: Option<(u32, &str)>,
        next: [OArg; 3],
        nw: OArg,
        part: &OArg,
        c: &OArg,
        r0: i64,
    ) -> Result<(), WindowError> {
        let d = i64::from(self.e.cfg.hidden);
        let coef = hc.is_some();
        let (base, scale) = match hc {
            Some((l, which)) => (
                self.e.weight(
                    format!("L{l}.{which}.base"),
                    Dt::F32,
                    &[6 * i64::from(self.e.cfg.hc_mult)],
                )?,
                self.e
                    .weight(format!("L{l}.{which}.scale"), Dt::F32, &[3])?,
            ),
            None => (part.clone(), part.clone()),
        };
        let n = self.e.n;
        let out = rows_of(
            &self.e,
            &self.e.buf("w.out".to_owned(), Dt::Bf16, &[n, d])?,
            Dt::Bf16,
            r0,
            n,
            d,
        )?;
        self.e.triton(
            "_finish_k",
            [n, 1, 1],
            vec![
                ("PART", part.clone()),
                ("BASE", base),
                ("SCALE", scale),
                ("PRE", if coef { next[0].clone() } else { part.clone() }),
                ("POST", if coef { next[1].clone() } else { part.clone() }),
                ("COMB", if coef { next[2].clone() } else { part.clone() }),
                ("C", c.clone()),
                ("NW", nw),
                ("OUT", out),
                ("eps", ef(dec(self.e.cfg.eps))),
                ("hc_eps", ef(dec(self.e.cfg.hc_eps))),
                ("post_alpha", ef(dec(self.e.cfg.hc_post_alpha))),
                ("D", ei(d)),
                ("NB", ei(40)),
                ("ITERS", ei(i64::from(self.e.cfg.hc_sinkhorn_iters))),
                ("COEF", eb(coef)),
                ("BLOCK", ei(gcd_i64(1024, d))),
                ("UNROLL", eb(true)),
                ("NORM_FIRST", eb(true)),
            ],
        )
    }

    fn post_only(&mut self, xout: &OArg) -> Result<(), WindowError> {
        self.pend = 0;
        if self.short {
            return self.e.post_only(Some(xout));
        }
        let prev = prefill_mhc_coefs(&self.e, self.e.coef)?;
        let x = self.e.streams()?;
        let g = gathered(&self.e, "")?;
        self.site_triton(
            x.clone(),
            Some(xout.clone()),
            Some(g),
            prev,
            None,
            None,
            x.clone(),
            x.clone(),
            None,
            0,
            false,
        )
    }

    fn final_pf(&mut self) -> Result<(), WindowError> {
        self.pend = 0;
        if self.short {
            return self.e.finish();
        }
        let n = self.e.n;
        let d = i64::from(self.e.cfg.hidden);
        let x = self.e.streams()?;
        let prev = prefill_mhc_coefs(&self.e, self.e.coef)?;
        let part = self
            .e
            .buf("L.mhc.part".to_owned(), Dt::F32, &[n, 4, 40, 32])?;
        let c = self.e.buf("L.mhc.c".to_owned(), Dt::Bf16, &[n, d])?;
        let g = gathered(&self.e, "")?;
        self.site_triton(
            x.clone(),
            Some(x.clone()),
            Some(g),
            prev.clone(),
            Some(prev[0].clone()),
            None,
            part.clone(),
            c.clone(),
            None,
            2,
            false,
        )?;
        let norm = self.e.weight("norm".to_owned(), Dt::F32, &[d])?;
        self.finish(None, prev, norm, &part, &c, 0)?;
        let v = crate::partition::share(
            self.e.cfg.vocab,
            self.e.o.rank as usize,
            self.e.o.world as usize,
        )
        .map_err(|_| WindowError::InvalidBlock)?
        .len as i64;
        let mut a: i64 = 0;
        while a < n {
            let m = (n - a).min(128);
            self.e.n = m;
            let out_role = ORole::Buf("w.out".to_owned());
            let xin = self
                .e
                .view(out_role, Dt::Bf16, &[m, d], &[d, 1], a * d * 2)?;
            let logit_role = ORole::Buf("w.logits".to_owned());
            let y = self
                .e
                .view(logit_role, Dt::F32, &[m, v], &[v, 1], a * v * 4)?;
            self.e.upstream("head", xin, d, v, y)?;
            self.e.n = n;
            a += 128;
        }
        let logits = self.e.buf("w.logits".to_owned(), Dt::F32, &[n, v])?;
        self.e.glue("kit_logits", vec![logits])
    }
}

// -- block_prefill_attn.zig --------------------------------------------------------------------------------------

fn rope_at(
    e: &mut Emitter<'_>,
    x: &OArg,
    heads: i64,
    dim: i64,
    positions: &str,
) -> Result<(), WindowError> {
    let n = e.n;
    let t = x.tensor().ok_or(WindowError::Unsupported)?;
    let xv = e.view(
        t.role.clone(),
        Dt::Bf16,
        &[n, heads, dim],
        &[heads * dim, dim, 1],
        0,
    )?;
    let cs = e.rope_table()?;
    let pos = e.tensor(ORole::Buf(positions.to_owned()), Dt::I64, &[n])?;
    e.triton(
        "_rope",
        [n, heads / 4, 1],
        vec![
            ("X", xv.clone()),
            ("x_rs", ei(heads * dim)),
            ("x_hs", ei(dim)),
            ("OUT", xv),
            ("o_rs", ei(heads * dim)),
            ("o_hs", ei(dim)),
            ("CS", cs),
            ("cs_rs", ei(64)),
            ("POS", pos),
            ("H", ei(heads)),
            ("NOPE", ei(dim - 64)),
            ("NB", ei(64)),
            ("HALF", ei(32)),
            ("BH", ei(4)),
            ("INV", eb(false)),
            ("COPY", eb(false)),
            ("PDL", eb(false)),
        ],
    )
}

fn slot_ring(e: &Emitter<'_>, layer: u32) -> Result<[OArg; 2], WindowError> {
    let r = 2 * i64::from(e.cfg.window);
    Ok([
        e.buf(format!("s.L{layer}.swa.v"), Dt::U8, &[r, 576])?,
        e.buf(format!("s.L{layer}.swa.s"), Dt::U8, &[r, 8])?,
    ])
}

fn swa(s: &Seg<'_>, layer: u32) -> Result<[OArg; 2], WindowError> {
    if s.staged {
        return Ok([
            s.e.buf("s.stage.v".to_owned(), Dt::U8, &[s.ring, 576])?,
            s.e.buf("s.stage.s".to_owned(), Dt::U8, &[s.ring, 8])?,
        ]);
    }
    slot_ring(&s.e, layer)
}

fn pool_attn(e: &Emitter<'_>, layer: u32) -> Result<[OArg; 2], WindowError> {
    let ratio = i64::from(e.cfg.compress_ratio(layer));
    let (v, s) = e.pool(layer, ratio)?;
    Ok([v, s])
}

fn prefill_selection(e: &Emitter<'_>, src: u32) -> Result<[OArg; 2], WindowError> {
    let k = i64::from(e.cfg.index_topk);
    Ok([
        e.view(
            ORole::Buf(format!("w.sel{src}")),
            Dt::I32,
            &[e.n, k],
            &[k, 1],
            e.row0 * k * 4,
        )?,
        e.view(
            ORole::Buf(format!("w.cnt{src}")),
            Dt::I32,
            &[e.n],
            &[1],
            e.cnt0 * 4,
        )?,
    ])
}

fn kv_store_pf(
    s: &mut Seg<'_>,
    lat: &OArg,
    rows: [OArg; 2],
    ratio: i64,
) -> Result<(), WindowError> {
    let pg = s.e.paging(ratio, true)?;
    let cs = s.e.rope_table()?;
    let pos = prefill_pos(&s.e)?;
    let n = s.e.n;
    let head_dim = i64::from(s.e.cfg.head_dim);
    let ring = if ratio == 0 { s.ring } else { 1 };
    let args = vec![
        ("LAT", lat.clone()),
        ("l_stride", ei(head_dim)),
        ("CS", cs),
        ("cs_stride", ei(64)),
        ("V", rows[0].clone()),
        ("S", rows[1].clone()),
        ("v_stride", ei(pg.vs)),
        ("s_stride", ei(pg.ss)),
        ("POS", pos),
        ("RATIO", ei(ratio)),
        ("RING", ei(ring)),
        ("PT", pg.pt),
        ("PSH", ei(pg.psh)),
        ("SL", OArg::None),
        ("PTS", ei(0)),
        ("ROWS", eb(false)),
        ("PDL", eb(false)),
    ];
    s.e.triton("_kv_store", [n, 1, 1], args)
}

impl<'a> Seg<'a> {
    fn compress(&mut self, layer: u32, projection: &OArg) -> Result<(), WindowError> {
        let n = self.e.n;
        let hd = i64::from(self.e.cfg.head_dim);
        let id = i64::from(self.e.cfg.index_dim);
        let ratio = i64::from(self.e.cfg.compress_ratio(layer));
        let buf = if ratio == 2 {
            let b = self.e.buf("L.cbuf".to_owned(), Dt::F32, &[n + 1, 2 * hd])?;
            let carry = self
                .e
                .buf(format!("s.L{layer}.carry"), Dt::F32, &[1, 2 * hd])?;
            self.e
                .glue("proj_carry", vec![carry, projection.clone(), b.clone()])?;
            b
        } else {
            projection.clone()
        };
        let lat = self.e.buf("L.lat".to_owned(), Dt::Bf16, &[n, hd])?;
        self.e.glue("zeros", vec![lat.clone()])?;
        let w = self
            .e
            .weight(format!("L{layer}.attn.comp_norm"), Dt::F32, &[hd])?;
        let pos = prefill_pos(&self.e)?;
        let eps = dec(self.e.cfg.eps);
        self.e.triton(
            "_pool_norm",
            [n, 1, 1],
            vec![
                ("BUF", buf),
                ("b_stride", ei(ratio * hd)),
                ("W", w),
                ("LAT", lat.clone()),
                ("POS", pos),
                ("n", ei(n)),
                ("EPS", ef(eps)),
                ("RATIO", ei(ratio)),
                ("SL", OArg::None),
                ("PREV", OArg::None),
                ("OFF", ei(0)),
                ("ROWS", eb(false)),
                ("PDL", eb(false)),
                ("CARRY", OArg::None),
                ("c_stride", ei(0)),
                ("SPLIT", eb(false)),
            ],
        )?;
        let rows = pool_attn(&self.e, layer)?;
        kv_store_pf(self, &lat, rows, ratio)?;
        let kp = self.e.buf("L.ix_k".to_owned(), Dt::Bf16, &[n, id])?;
        self.proj(
            &format!("L{layer}.attn.ix_wk"),
            Form::Strips,
            lat,
            hd,
            id,
            &kp,
        )?;
        let kpg = self.e.paging(ratio, false)?;
        let w2 = self
            .e
            .weight(format!("L{layer}.attn.ix_knorm"), Dt::F32, &[id])?;
        let cs = self.e.rope_table()?;
        let ik = self.e.index_keys(layer)?;
        let pos2 = prefill_pos(&self.e)?;
        let eps2 = dec(self.e.cfg.eps);
        self.e.triton(
            "_index_k",
            [n, 1, 1],
            vec![
                ("KP", kp),
                ("k_stride", ei(id)),
                ("W", w2),
                ("CS", cs),
                ("cs_stride", ei(64)),
                ("IK", ik),
                ("POS", pos2),
                ("EPS", ef(eps2)),
                ("RATIO", ei(ratio)),
                ("PT", kpg.pt),
                ("PSH", ei(kpg.psh)),
                ("KFP8", eb(true)),
                ("SL", OArg::None),
                ("PTS", ei(0)),
                ("ROWS", eb(false)),
                ("PDL", eb(false)),
            ],
        )
    }

    fn block_pos(&mut self, j: usize, a: i64) -> Result<OArg, WindowError> {
        let p = self.e.buf(format!("L.ix.pos{j}"), Dt::I32, &[1])?;
        self.e
            .glue("block_pos", vec![p.clone(), ei(self.e.start + a)])?;
        Ok(p)
    }

    fn comp_proj(&mut self, layer: u32) -> Result<OArg, WindowError> {
        let n = self.e.n;
        let d = i64::from(self.e.cfg.hidden);
        let hd = i64::from(self.e.cfg.head_dim);
        let x = self.e.buf("w.out".to_owned(), Dt::Bf16, &[n, d])?;
        let cw = self.e.buf("L.comp".to_owned(), Dt::Bf16, &[n, hd])?;
        self.proj(
            &format!("L{layer}.attn.comp_wkv"),
            Form::Lanes,
            x.clone(),
            d,
            hd,
            &cw,
        )?;
        if self.e.cfg.compress_ratio(layer) == 2 {
            let cg = self.e.buf("L.comp_gate".to_owned(), Dt::Bf16, &[n, hd])?;
            self.proj(
                &format!("L{layer}.attn.comp_wgate"),
                Form::Lanes,
                x,
                d,
                hd,
                &cg,
            )?;
            let p = self
                .e
                .buf(format!("w.L{layer}.proj"), Dt::F32, &[n, 2 * hd])?;
            self.e.glue("proj", vec![cw, cg, p.clone()])?;
            return Ok(p);
        }
        let p = self.e.buf("L.proj".to_owned(), Dt::F32, &[n, hd])?;
        self.e.glue("proj", vec![cw, p.clone()])?;
        Ok(p)
    }

    fn encoder_end(&mut self, layer: u32) -> Result<(), WindowError> {
        if self.e.cfg.mode(layer) != crate::config::Mode::Full {
            return Err(WindowError::Unsupported);
        }
        let p = self.comp_proj(layer)?;
        let Some(segs) = self.multi.clone() else {
            self.compress(layer, &p)?;
            let st = stash_args(&self.e)?;
            return self.e.glue("ced_stash", st);
        };
        let total = self.e.n;
        for (j, sp) in segs.iter().enumerate() {
            self.enter(*sp, j)?;
            let stride = p.tensor().map_or(0, |t| t.stride[0]);
            let prow = rows_of(&self.e, &p, Dt::F32, self.e.row0, self.e.n, stride)?;
            self.compress(layer, &prow)?;
            let st = stash_args(&self.e)?;
            self.e.glue("ced_stash", st)?;
        }
        self.leave(total)
    }

    fn attention(&mut self, layer: u32) -> Result<(), WindowError> {
        let n = self.e.n;
        let d = i64::from(self.e.cfg.hidden);
        let md = self.e.cfg.mode(layer);
        let h = i64::from(self.e.rank_heads()?);
        let hd = i64::from(self.e.cfg.head_dim);
        let ih = i64::from(self.e.cfg.index_heads);
        let id = i64::from(self.e.cfg.index_dim);
        let x = self.e.buf("w.out".to_owned(), Dt::Bf16, &[n, d])?;
        let indexer = md == crate::config::Mode::Full || md == crate::config::Mode::Reindex;
        let own_kv = md == crate::config::Mode::Full && self.part != Part::Decoder;
        let ql = i64::from(self.e.cfg.q_lora);
        let qa = self.e.buf("L.qa".to_owned(), Dt::Bf16, &[n, ql])?;
        let kva = self.e.buf("L.kva".to_owned(), Dt::Bf16, &[n, hd])?;
        self.proj(
            &format!("L{layer}.attn.wq_a"),
            Form::Lanes,
            x.clone(),
            d,
            ql,
            &qa,
        )?;
        self.proj(
            &format!("L{layer}.attn.wkv"),
            Form::Lanes,
            x.clone(),
            d,
            hd,
            &kva,
        )?;
        let cproj = if own_kv {
            Some(self.comp_proj(layer)?)
        } else {
            None
        };
        let qn = self.e.buf("L.qn".to_owned(), Dt::Bf16, &[n, ql])?;
        let kv = self.e.buf("L.kv".to_owned(), Dt::Bf16, &[n, hd])?;
        let wa = self
            .e
            .weight(format!("L{layer}.attn.q_norm"), Dt::F32, &[ql])?;
        let wb = self
            .e
            .weight(format!("L{layer}.attn.kv_norm"), Dt::F32, &[hd])?;
        let eps = dec(self.e.cfg.eps);
        self.e.triton(
            "_rms2",
            [n, 2, 1],
            vec![
                ("XA", qa),
                ("xa_rs", ei(ql)),
                ("WA", wa),
                ("OA", qn.clone()),
                ("oa_rs", ei(ql)),
                ("KA", ei(ql)),
                ("inv_ka", ef(1.0 / ql as f64)),
                ("XB", kva),
                ("xb_rs", ei(hd)),
                ("WB", wb),
                ("OB", kv.clone()),
                ("ob_rs", ei(hd)),
                ("KB", ei(hd)),
                ("inv_kb", ef(1.0 / hd as f64)),
                ("eps", ef(eps)),
                ("BK", ei(512)),
                ("NARROW", eb(true)),
                ("PDL", eb(false)),
            ],
        )?;
        let q = self.e.buf("L.q".to_owned(), Dt::Bf16, &[n, h * hd])?;
        self.proj(
            &format!("L{layer}.attn.wq_b"),
            Form::Lanes,
            qn.clone(),
            ql,
            h * hd,
            &q,
        )?;
        let qi = self.e.buf("L.qi".to_owned(), Dt::Bf16, &[n, ih * id])?;
        if indexer {
            self.proj(
                &format!("L{layer}.attn.ix_wq_b"),
                Form::Lanes,
                qn,
                ql,
                ih * id,
                &qi,
            )?;
        }
        if self.short {
            self.e.prefetch_o(layer)?;
        }
        let positions = if self.multi.is_some() {
            "w.mpos64"
        } else {
            "w.pos64"
        };
        rope_at(&mut self.e, &q, h, hd, positions)?;
        if indexer {
            rope_at(&mut self.e, &qi, ih, id, positions)?;
            let w64 = self.e.buf("L.ix_w64".to_owned(), Dt::F64, &[n, ih])?;
            let wp = self
                .e
                .weight(format!("L{layer}.attn.ix_wp"), Dt::F32, &[ih, d])?;
            self.e.triton(
                "_plain",
                [n, ih, 1],
                vec![
                    ("X", x),
                    ("x_rs", ei(d)),
                    ("W", wp),
                    ("w_rs", ei(d)),
                    ("OUT", w64.clone()),
                    ("K", ei(d)),
                    ("N", ei(ih)),
                    ("BK", ei(256)),
                    ("PDL", eb(false)),
                    ("BF16", eb(false)),
                ],
            )?;
            let iw = self.e.buf("L.ix_w".to_owned(), Dt::F32, &[n, ih])?;
            self.e.glue("ix_w", vec![w64, iw])?;
        }
        let groups = i64::from(self.e.rank_groups()?);
        if (!prefill_heads::padded(h) && h % block_prefill::BMQ != 0) || h % groups != 0 {
            return Err(WindowError::Unsupported);
        }
        if prefill_heads::padded(h) && prefill_heads::CORE_HEADS % (h / groups) != 0 {
            return Err(WindowError::Unsupported);
        }
        let core_q = if prefill_heads::padded(h) {
            let full = self.e.buf(
                "L.pf.q32".to_owned(),
                Dt::Bf16,
                &[n, prefill_heads::CORE_HEADS * hd],
            )?;
            self.e.glue("pf_heads_q", vec![q, full.clone()])?;
            full
        } else {
            q
        };
        let hg = h / groups;
        let o = self
            .e
            .buf("L.o".to_owned(), Dt::Bf16, &[groups, n, hg * hd])?;
        if let Some(segs) = self.multi.clone() {
            for (j, sp) in segs.iter().enumerate() {
                self.enter(*sp, j)?;
                self.core(layer, &core_q, &kv, cproj.as_ref(), own_kv, indexer, &o, n)?;
            }
            self.leave(n)?;
        } else {
            self.core(layer, &core_q, &kv, cproj.as_ref(), own_kv, indexer, &o, n)?;
        }
        let ol = i64::from(self.e.cfg.o_lora);
        let gk = hg * hd;
        let z = Out::new(ORole::Buf("L.z".to_owned()), Dt::Bf16, groups * ol);
        let k = self.pieces();
        if k == 1 {
            let mut g: i64 = 0;
            while g < groups {
                let zg = Out {
                    offset: g * ol * 2,
                    ..z.clone()
                };
                let ot = o.tensor().ok_or(WindowError::Unsupported)?;
                let xin = self.e.view(
                    ot.role.clone(),
                    Dt::Bf16,
                    &[n, gk],
                    &[gk, 1],
                    g * n * gk * 2,
                )?;
                self.matmul(
                    &format!("L{layer}.attn.wo_a.{g}"),
                    Form::Lanes,
                    xin,
                    gk,
                    ol,
                    zg,
                )?;
                g += 1;
            }
            let zarg = self.e.buf("L.z".to_owned(), Dt::Bf16, &[n, groups * ol])?;
            let part = self.e.buf("L.part".to_owned(), Dt::Bf16, &[n, d])?;
            return self.proj(
                &format!("L{layer}.attn.wo_b"),
                Form::Lanes,
                zarg,
                groups * ol,
                d,
                &part,
            );
        }
        let part = self.e.buf("L.part".to_owned(), Dt::Bf16, &[n, d])?;
        let zall = self.e.buf("L.z".to_owned(), Dt::Bf16, &[n, groups * ol])?;
        let gath = self.recv("attn")?;
        let mut p: i64 = 0;
        while p < k {
            let r = Self::piece_at(n, k, p);
            let m = r[1] - r[0];
            self.e.n = m;
            let mut g: i64 = 0;
            while g < groups {
                let zg = Out {
                    role: ORole::Buf("L.z".to_owned()),
                    dt: Dt::Bf16,
                    stride: groups * ol,
                    offset: g * ol * 2 + r[0] * groups * ol * 2,
                };
                let ot = o.tensor().ok_or(WindowError::Unsupported)?;
                let xin = self.e.view(
                    ot.role.clone(),
                    Dt::Bf16,
                    &[m, gk],
                    &[gk, 1],
                    (g * n + r[0]) * gk * 2,
                )?;
                self.matmul(
                    &format!("L{layer}.attn.wo_a.{g}"),
                    Form::Lanes,
                    xin,
                    gk,
                    ol,
                    zg,
                )?;
                g += 1;
            }
            let zrow = rows_of(&self.e, &zall, Dt::Bf16, r[0], m, groups * ol)?;
            let pt = part.tensor().ok_or(WindowError::Unsupported)?;
            let out = Out {
                role: pt.role.clone(),
                dt: Dt::Bf16,
                stride: d,
                offset: r[0] * d * 2,
            };
            self.matmul(
                &format!("L{layer}.attn.wo_b"),
                Form::Lanes,
                zrow,
                groups * ol,
                d,
                out,
            )?;
            self.e.n = n;
            self.send_piece(&part, &gath, r[0], m, p, k)?;
            p += 1;
        }
        self.sent_attn = true;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn core(
        &mut self,
        layer: u32,
        q: &OArg,
        kv: &OArg,
        cproj: Option<&OArg>,
        own_kv: bool,
        indexer: bool,
        o: &OArg,
        total: i64,
    ) -> Result<(), WindowError> {
        let n = self.e.n;
        let ratio = i64::from(self.e.cfg.compress_ratio(layer));
        let real_heads = i64::from(self.e.rank_heads()?);
        let pad = prefill_heads::padded(real_heads);
        let h = if pad {
            prefill_heads::CORE_HEADS
        } else {
            real_heads
        };
        let hd = i64::from(self.e.cfg.head_dim);
        let groups = i64::from(self.e.rank_groups()?);
        let hg = real_heads / groups;
        let rows = swa(self, layer)?;
        let slot = slot_ring(&self.e, layer)?;
        let w = i64::from(self.e.cfg.window);
        let ring0 = 2 * w;
        if self.staged {
            let start = self.e.start;
            self.e.glue(
                "stage_in",
                vec![
                    rows[0].clone(),
                    rows[1].clone(),
                    ei(self.ring),
                    slot[0].clone(),
                    slot[1].clone(),
                    ei(ring0),
                    ei((start - w + 1).max(0)),
                    ei(start),
                ],
            )?;
        }
        let kvrows = rows_of(&self.e, kv, Dt::Bf16, self.e.row0, n, hd)?;
        kv_store_pf(self, &kvrows, rows.clone(), 0)?;
        if own_kv {
            let cp = cproj.ok_or(WindowError::Unsupported)?;
            let stride = cp.tensor().map_or(0, |t| t.stride[0]);
            let cprow = rows_of(&self.e, cp, Dt::F32, self.e.row0, n, stride)?;
            self.compress(layer, &cprow)?;
        }
        if indexer {
            self.select(layer)?;
        }
        let lo = self.e.buf("w.lo".to_owned(), Dt::I32, &[n])?;
        let mut cv = rows[0].clone();
        let mut cs = rows[1].clone();
        let mut tok = lo.clone();
        let mut cnt = lo.clone();
        let mut t_stride: i64 = 0;
        let mut fpg = crate::block_window::Paging {
            pt: OArg::None,
            psh: 0,
            vs: 0,
            ss: 0,
        };
        if ratio > 0 {
            let src = self
                .e
                .cfg
                .kv_source(layer)
                .ok_or(WindowError::InvalidBlock)?;
            let sel_src = self
                .e
                .cfg
                .index_source(layer)
                .ok_or(WindowError::InvalidBlock)?;
            let sel = prefill_selection(&self.e, sel_src)?;
            cnt = sel[1].clone();
            t_stride = i64::from(self.e.cfg.index_topk);
            if self.e.o.pool.is_some_and(|p| p.split) {
                let got = if indexer {
                    let sr = i64::from(self.e.cfg.compress_ratio(src));
                    self.e.exchange(src, sr, &sel[0])?
                } else {
                    let sr = i64::from(self.e.cfg.compress_ratio(src));
                    self.e.received(src, sr)?
                };
                cv = got.cv;
                cs = got.cs;
                tok = got.tok;
            } else {
                let p = pool_attn(&self.e, src)?;
                cv = p[0].clone();
                cs = p[1].clone();
                tok = sel[0].clone();
                let sr = i64::from(self.e.cfg.compress_ratio(src));
                if self.e.o.pool.is_some() {
                    let pg = self.e.paging(sr, false)?;
                    fpg = crate::block_window::Paging {
                        pt: pg.pt,
                        psh: pg.psh,
                        vs: 0,
                        ss: 0,
                    };
                }
            }
        }
        let real_sink = self
            .e
            .weight(format!("L{layer}.attn.sink"), Dt::F32, &[real_heads])?;
        let sink = if pad {
            let full = self.e.buf(
                "L.pf.sink32".to_owned(),
                Dt::F32,
                &[prefill_heads::CORE_HEADS],
            )?;
            self.e
                .glue("pf_heads_sink", vec![real_sink, full.clone()])?;
            full
        } else {
            real_sink
        };
        let output = if pad {
            self.e
                .buf("L.pf.o32".to_owned(), Dt::Bf16, &[h / hg, total, hg * hd])?
        } else {
            o.clone()
        };
        let ot = output.tensor().ok_or(WindowError::Unsupported)?;
        let out_view = self.e.view(
            ot.role.clone(),
            Dt::Bf16,
            &[h / hg, n, hg * hd],
            &[total * hg * hd, hg * hd, 1],
            self.e.row0 * hg * hd * 2,
        )?;
        let qt = q.tensor().ok_or(WindowError::Unsupported)?;
        let qview = self.e.view(
            qt.role.clone(),
            Dt::Bf16,
            &[n, h, hd],
            &[h * hd, hd, 1],
            self.e.row0 * h * hd * 2,
        )?;
        let posv = prefill_pos(&self.e)?;
        let cs_tab = self.e.rope_table()?;
        let cvs = cv.tensor().map_or(0, |t| t.stride[0]);
        let css = cs.tensor().map_or(0, |t| t.stride[0]);
        let scale = (1.0 / hd as f64).sqrt();
        self.e.triton(
            "_fused",
            [n, h / block_prefill::BMQ, 1],
            vec![
                ("Q", qview),
                ("CV", cv),
                ("CSC", cs),
                ("cvs", ei(cvs)),
                ("css", ei(css)),
                ("TOK", tok),
                ("t_stride", ei(t_stride)),
                ("CNT", cnt),
                ("SV", rows[0].clone()),
                ("SSC", rows[1].clone()),
                ("svs", ei(576)),
                ("sss", ei(8)),
                ("LO", lo),
                ("POS", posv),
                ("SINK", sink),
                ("CS", cs_tab),
                ("cs_stride", ei(64)),
                ("OUT", out_view.clone()),
                ("H", ei(h)),
                ("KT", ei(block_prefill::KT)),
                ("BMQ", ei(block_prefill::BMQ)),
                ("SCALE", ef(scale)),
                ("RING", ei(self.ring)),
                ("WINDOW", ei(w)),
                ("COMP", eb(ratio > 0)),
                ("PT", fpg.pt),
                ("PSH", ei(fpg.psh)),
                ("HG", ei(hg)),
                ("OR", ei(total)),
            ],
        )?;
        if pad {
            let ot2 = o.tensor().ok_or(WindowError::Unsupported)?;
            let dst = self.e.view(
                ot2.role.clone(),
                Dt::Bf16,
                &[groups, n, hg * hd],
                &[total * hg * hd, hg * hd, 1],
                self.e.row0 * hg * hd * 2,
            )?;
            self.e.glue("pf_heads_out", vec![out_view, dst])?;
        }
        if self.staged {
            let end = self.e.end();
            self.e.glue(
                "stage_out",
                vec![
                    slot[0].clone(),
                    slot[1].clone(),
                    ei(ring0),
                    rows[0].clone(),
                    rows[1].clone(),
                    ei(self.ring),
                    ei((end - w).max(0)),
                    ei(end),
                ],
            )?;
        }
        Ok(())
    }
}

// -- block_prefill_select.zig ------------------------------------------------------------------------------------

fn cands(e: &Emitter<'_>) -> Result<OArg, WindowError> {
    let cb = i64::from(e.cfg.candidate_blocks);
    e.view(
        ORole::Buf("w.cand".to_owned()),
        Dt::I32,
        &[e.n, cb],
        &[cb, 1],
        e.row0 * cb * 4,
    )
}

impl<'a> Seg<'a> {
    #[allow(clippy::too_many_arguments)]
    fn scores(
        &mut self,
        keys_of: u32,
        ratio: i64,
        a: i64,
        rows: i64,
        p: &OArg,
        nk: i64,
        keys: Option<&OArg>,
        cbs: i64,
    ) -> Result<OArg, WindowError> {
        let ih = i64::from(self.e.cfg.index_heads);
        let id = i64::from(self.e.cfg.index_dim);
        let out = self.e.buf("L.ix.scores".to_owned(), Dt::F32, &[rows, nk])?;
        let spg = self.e.paging(ratio, false)?;
        let qi = self.e.view(
            ORole::Buf("L.qi".to_owned()),
            Dt::Bf16,
            &[rows, ih, id],
            &[ih * id, id, 1],
            (self.e.row0 + a) * ih * id * 2,
        )?;
        let w = self.e.view(
            ORole::Buf("L.ix_w".to_owned()),
            Dt::F32,
            &[rows, ih],
            &[ih, 1],
            (self.e.row0 + a) * ih * 4,
        )?;
        let ik = self.e.index_keys(keys_of)?;
        let kstride = if cbs > 0 {
            keys.and_then(|k| k.tensor().map(|t| t.shape[1]))
                .unwrap_or(cbs)
        } else {
            nk
        };
        let keys_arg = keys.cloned().unwrap_or_else(|| out.clone());
        let ws = 1.0 / (ih as f64).sqrt();
        let scale = 1.0 / (id as f64).sqrt();
        self.e.triton(
            "_scores",
            [rows, cdiv(nk, 64), 1],
            vec![
                ("QI", qi),
                ("W", w),
                ("w_stride", ei(ih)),
                ("IK", ik),
                ("OUT", out.clone()),
                ("POS", p.clone()),
                ("KEYS", keys_arg),
                ("k_stride", ei(kstride)),
                ("NK", ei(nk)),
                ("o_stride", ei(nk)),
                ("RATIO", ei(ratio)),
                ("H", ei(ih)),
                ("D", ei(id)),
                ("BP", ei(64)),
                ("WS", ef(ws)),
                ("SCALE", ef(scale)),
                ("GATHER", eb(keys.is_some())),
                ("PT", spg.pt.clone()),
                ("PSH", ei(spg.psh)),
                ("KFP8", eb(true)),
                ("SL", OArg::None),
                ("PTS", ei(0)),
                ("ROWS", eb(false)),
                ("CBS", ei(cbs)),
            ],
        )?;
        Ok(out)
    }

    fn sort_keys(
        &mut self,
        sc: &OArg,
        rows: i64,
        nk: i64,
        posn: Option<&OArg>,
    ) -> Result<OArg, WindowError> {
        let k = self.e.buf("L.ix.keys".to_owned(), Dt::I64, &[rows, nk])?;
        let pos_arg = posn.cloned().unwrap_or_else(|| sc.clone());
        self.e.triton(
            "_keys",
            [rows, cdiv(nk, 1024), 1],
            vec![
                ("S", sc.clone()),
                ("s_stride", ei(nk)),
                ("K", k.clone()),
                ("k_stride", ei(nk)),
                ("POSN", pos_arg),
                ("p_stride", ei(nk)),
                ("NK", ei(nk)),
                ("BLOCK", ei(1024)),
                ("GATHER", eb(posn.is_some())),
            ],
        )?;
        Ok(k)
    }

    #[allow(clippy::too_many_arguments)]
    fn candidates(
        &mut self,
        sc: &OArg,
        a: i64,
        rows: i64,
        nk: i64,
        p: &OArg,
        ratio: i64,
    ) -> Result<(), WindowError> {
        let cbs = i64::from(self.e.cfg.candidate_block_size);
        let cb = i64::from(self.e.cfg.candidate_blocks);
        let nb = cdiv(nk, cbs);
        let k = self.e.buf("L.ix.bkeys".to_owned(), Dt::I64, &[rows, nb])?;
        self.e.triton(
            "_block_keys",
            [rows, cdiv(nb, 256), 1],
            vec![
                ("S", sc.clone()),
                ("s_stride", ei(nk)),
                ("K", k.clone()),
                ("k_stride", ei(nb)),
                ("POS", p.clone()),
                ("NB", ei(nb)),
                ("RATIO", ei(ratio)),
                ("BS", ei(cbs)),
                ("TB", ei(256)),
                ("ROWS", eb(false)),
            ],
        )?;
        let cv = rows_of(&self.e, &cands(&self.e)?, Dt::I32, a, rows, cb)?;
        self.e.glue("topk", vec![k, cv, ei(cb)])
    }

    fn step(&self, per_row: i64) -> i64 {
        if self.e.n > 16 {
            16.max(self.e.o.index_budget / per_row.max(1))
        } else {
            self.e.n
        }
    }

    fn select(&mut self, layer: u32) -> Result<(), WindowError> {
        let n = self.e.n;
        let md = self.e.cfg.mode(layer);
        let src = self
            .e
            .cfg
            .kv_source(layer)
            .ok_or(WindowError::InvalidBlock)?;
        let ratio = i64::from(self.e.cfg.compress_ratio(layer));
        let topk = i64::from(self.e.cfg.index_topk);
        let cbs = i64::from(self.e.cfg.candidate_block_size);
        let cb = i64::from(self.e.cfg.candidate_blocks);
        let sel = prefill_selection(&self.e, layer)?;
        let reindexing =
            md == crate::config::Mode::Reindex && self.e.cfg.uses_candidates(layer) && self.cand;
        let nvis = (self.e.end() / ratio).max(1);
        let streamed = !self.e.cfg.is_candidate_source(layer)
            && !reindexing
            && n > 16
            && nvis >= block_prefill::STREAM_MIN
            && self.e.cfg.index_topk.count_ones() == 1;
        let fits = if reindexing {
            n * cb * cbs * 16 <= self.e.o.index_budget
        } else {
            n * nvis * 12 <= self.e.o.index_budget
        };
        if n <= block_prefill::DTOPK_ROWS && fits && !streamed {
            let cand = cands(&self.e)?;
            if reindexing {
                let pos = prefill_pos(&self.e)?;
                let sc = self.scores(src, ratio, 0, n, &pos, cb * cbs, Some(&cand), cbs)?;
                return self.e.topk_of(layer, &sc, &cand, cb * cbs, ratio, false);
            }
            let pos = prefill_pos(&self.e)?;
            let sc = self.scores(src, ratio, 0, n, &pos, nvis, None, 0)?;
            self.e.topk_of(layer, &sc, &cand, nvis, ratio, false)?;
            if self.e.cfg.is_candidate_source(layer) {
                self.cand = true;
            }
            return Ok(());
        }
        if md == crate::config::Mode::Reindex && self.e.cfg.uses_candidates(layer) && self.cand {
            let nk = cb * cbs;
            let whole = n * nk * 16 <= self.e.o.index_budget;
            let st = if whole { n } else { self.step(nk * 16) };
            let mut a: i64 = 0;
            let mut j: usize = 0;
            while a < n {
                let rows = st.min(n - a);
                let p = if whole {
                    prefill_pos(&self.e)?
                } else {
                    self.block_pos(j, a)?
                };
                let ck = self.e.buf("L.ix.ckeys".to_owned(), Dt::I32, &[rows, nk])?;
                let ca = rows_of(&self.e, &cands(&self.e)?, Dt::I32, a, rows, cb)?;
                self.e.glue("cand_keys", vec![ca, ck.clone(), ei(cbs)])?;
                let sc = self.scores(src, ratio, a, rows, &p, nk, Some(&ck), 0)?;
                let keys = self.sort_keys(&sc, rows, nk, Some(&ck))?;
                let srow = rows_of(&self.e, &sel[0], Dt::I32, a, rows, topk)?;
                self.e.glue("topk", vec![keys, srow, ei(topk)])?;
                a += st;
                j += 1;
            }
        } else {
            let cand = self.e.cfg.is_candidate_source(layer);
            if streamed {
                self.stream_select(src, ratio, topk, &sel[0])?;
                let pos64 = self.e.buf("w.pos64".to_owned(), Dt::I64, &[n])?;
                self.e.glue(
                    "counts",
                    vec![sel[0].clone(), sel[1].clone(), pos64, ei(ratio)],
                )?;
                return Ok(());
            }
            let whole = n * nvis * 12 <= self.e.o.index_budget;
            let st = if whole { n } else { self.step(nvis * 12) };
            let mut a: i64 = 0;
            let mut j: usize = 0;
            while a < n {
                let rows = st.min(n - a);
                let p = if whole {
                    prefill_pos(&self.e)?
                } else {
                    self.block_pos(j, a)?
                };
                let nk = if whole {
                    nvis
                } else {
                    ((self.e.start + a + rows) / ratio).max(1)
                };
                let sc = self.scores(src, ratio, a, rows, &p, nk, None, 0)?;
                let keys = self.sort_keys(&sc, rows, nk, None)?;
                let srow = rows_of(&self.e, &sel[0], Dt::I32, a, rows, topk)?;
                self.e.glue("topk", vec![keys, srow, ei(topk)])?;
                if cand {
                    self.candidates(&sc, a, rows, nk, &p, ratio)?;
                }
                a += st;
                j += 1;
            }
            if cand {
                self.cand = true;
            }
        }
        let n64 = self.e.n;
        let pos64 = self.e.buf("w.pos64".to_owned(), Dt::I64, &[n64])?;
        self.e.glue(
            "counts",
            vec![sel[0].clone(), sel[1].clone(), pos64, ei(ratio)],
        )
    }

    fn stream_select(
        &mut self,
        src: u32,
        ratio: i64,
        topk: i64,
        out: &OArg,
    ) -> Result<(), WindowError> {
        let n = self.e.n;
        let ih = i64::from(self.e.cfg.index_heads);
        let id = i64::from(self.e.cfg.index_dim);
        let st = longpf::plan(n, (self.e.end() / ratio).max(1), topk);
        let spg = self.e.paging(ratio, false)?;
        let mut a: i64 = 0;
        let mut j: usize = 0;
        while a < n {
            let rows = st.min(n - a);
            let p = if st >= n {
                prefill_pos(&self.e)?
            } else {
                self.block_pos(j, a)?
            };
            let nk = ((self.e.start + a + rows) / ratio).max(1);
            let ns = longpf::splits(nk);
            let buf = self
                .e
                .buf("L.ix.stream".to_owned(), Dt::I64, &[rows, ns, 2 * topk])?;
            let qi = self.e.view(
                ORole::Buf("L.qi".to_owned()),
                Dt::Bf16,
                &[rows, ih, id],
                &[ih * id, id, 1],
                (self.e.row0 + a) * ih * id * 2,
            )?;
            let w = self.e.view(
                ORole::Buf("L.ix_w".to_owned()),
                Dt::F32,
                &[rows, ih],
                &[ih, 1],
                (self.e.row0 + a) * ih * 4,
            )?;
            let ik = self.e.index_keys(src)?;
            let ws = 1.0 / (ih as f64).sqrt();
            let scale = 1.0 / (id as f64).sqrt();
            if [1, 2, 4].contains(&self.e.o.stream_rb) {
                let rb = self.e.o.stream_rb;
                let name = match rb {
                    1 => "_stream_pf",
                    2 => "_stream_rb2",
                    _ => "_stream_rb4",
                };
                self.e.triton(
                    name,
                    [cdiv(rows, rb), ns, 1],
                    vec![
                        ("QI", qi),
                        ("W", w),
                        ("w_stride", ei(ih)),
                        ("IK", ik),
                        ("POS", p),
                        ("R", ei(rows)),
                        ("BUF", buf.clone()),
                        ("nsplit", ei(ns)),
                        ("RATIO", ei(ratio)),
                        ("H", ei(ih)),
                        ("D", ei(id)),
                        ("BP", ei(64)),
                        ("WS", ef(ws)),
                        ("SCALE", ef(scale)),
                        ("SPLIT", ei(longpf::SPLIT_KEYS)),
                        ("K", ei(topk)),
                        ("CAP", ei(2 * topk)),
                        ("PT", spg.pt.clone()),
                        ("PSH", ei(spg.psh)),
                        ("KFP8", eb(true)),
                    ],
                )?;
            } else {
                self.e.triton(
                    "_stream",
                    [rows, ns, 1],
                    vec![
                        ("QI", qi),
                        ("W", w),
                        ("w_stride", ei(ih)),
                        ("IK", ik),
                        ("POS", p),
                        ("KEYS", buf.clone()),
                        ("k_stride", ei(0)),
                        ("NK", ei(nk)),
                        ("BUF", buf.clone()),
                        ("nsplit", ei(ns)),
                        ("RATIO", ei(ratio)),
                        ("H", ei(ih)),
                        ("D", ei(id)),
                        ("BP", ei(64)),
                        ("WS", ef(ws)),
                        ("SCALE", ef(scale)),
                        ("MODE", ei(0)),
                        ("SPLIT", ei(longpf::SPLIT_KEYS)),
                        ("K", ei(topk)),
                        ("CAP", ei(2 * topk)),
                        ("BS", ei(8)),
                        ("PT", spg.pt.clone()),
                        ("PSH", ei(spg.psh)),
                        ("KFP8", eb(true)),
                    ],
                )?;
            }
            let keys = self
                .e
                .buf("L.ix.keys".to_owned(), Dt::I64, &[rows, ns * topk])?;
            let orow = rows_of(&self.e, out, Dt::I32, a, rows, topk)?;
            self.e
                .glue("stream_merge", vec![buf, orow, ei(topk), keys])?;
            a += st;
            j += 1;
        }
        Ok(())
    }
}

// -- block_prefill_moe.zig and gm2pf.emit -----------------------------------------------------------------------

struct RoutedOwned {
    l: u32,
    pre: String,
    p: i64,
    et: i64,
    d: i64,
    i: i64,
    pk: OArg,
    xg: OArg,
    xu: OArg,
    xd: OArg,
    y: OArg,
    ticket: OArg,
    limit: f64,
    widths: Option<[u32; 2]>,
}

#[allow(clippy::too_many_arguments)]
fn gm2_plan_of(
    e: &mut Emitter<'_>,
    r: &RoutedOwned,
    tag: &str,
    j: i64,
    k2: i64,
    dn: bool,
    tmax: i64,
    pass: i64,
) -> Result<[OArg; 5], WindowError> {
    let p = [
        e.buf(format!("L.gm.{tag}{j}.order"), Dt::I32, &[r.p])?,
        e.buf(format!("L.gm.{tag}{j}.pe"), Dt::I32, &[tmax])?,
        e.buf(format!("L.gm.{tag}{j}.poff"), Dt::I32, &[tmax])?,
        e.buf(format!("L.gm.{tag}{j}.pcnt"), Dt::I32, &[tmax])?,
        e.buf(format!("L.gm.{tag}{j}.npass"), Dt::I32, &[1])?,
    ];
    e.glue(
        "gm_plan",
        vec![
            r.pk.clone(),
            p[0].clone(),
            p[1].clone(),
            p[2].clone(),
            p[3].clone(),
            p[4].clone(),
            ei(k2),
            eb(dn),
            ei(pass),
            ei(r.et),
        ],
    )?;
    Ok(p)
}

fn gm2_ticket_at(e: &Emitter<'_>, r: &RoutedOwned, i: i64) -> Result<OArg, WindowError> {
    let t = r.ticket.tensor().ok_or(WindowError::Unsupported)?;
    e.view(t.role.clone(), Dt::I32, &[1], &[1], i * 4)
}

#[allow(clippy::too_many_arguments)]
fn gm2_gateup(
    e: &mut Emitter<'_>,
    r: &RoutedOwned,
    tab: &[OArg; 3],
    k2g: &OArg,
    p: &[OArg; 5],
    j: i64,
    cfg: i64,
) -> Result<(), WindowError> {
    let t = gm2_ticket_at(e, r, j)?;
    let w1 = e.weight(format!("{}.w1.svh", r.pre), Dt::F16, &[r.et, r.i])?;
    let w3 = e.weight(format!("{}.w3.svh", r.pre), Dt::F16, &[r.et, r.i])?;
    let w2 = e.weight(format!("{}.w2.suh", r.pre), Dt::F16, &[r.et, r.i])?;
    e.ext(
        "tf_dsv41_x3gm_v1.gateup2",
        vec![
            r.xg.clone(),
            r.xu.clone(),
            tab[0].clone(),
            tab[1].clone(),
            k2g.clone(),
            p[0].clone(),
            p[1].clone(),
            p[2].clone(),
            p[3].clone(),
            p[4].clone(),
            t,
            w1,
            w3,
            w2,
            r.xd.clone(),
            ei(r.d),
            ei(r.i),
            eb(false),
            ei(cfg),
            eb(true),
            ef(r.limit),
            eb(true),
        ],
    )
}

fn gm2_down(
    e: &mut Emitter<'_>,
    r: &RoutedOwned,
    td: &OArg,
    k2d: &OArg,
    p: &[OArg; 5],
    j: i64,
) -> Result<(), WindowError> {
    let t = gm2_ticket_at(e, r, gm2pf::MAX_WIDTHS + j)?;
    let w = e.weight(format!("{}.w2.svh", r.pre), Dt::F16, &[r.et, r.d])?;
    e.ext(
        "tf_dsv41_x3gm_v1.down2",
        vec![
            r.xd.clone(),
            td.clone(),
            k2d.clone(),
            p[0].clone(),
            p[1].clone(),
            p[2].clone(),
            p[3].clone(),
            p[4].clone(),
            t,
            w,
            r.y.clone(),
            ei(r.i),
            ei(r.d),
            ei(gm2pf::CFG_DN),
            eb(true),
            eb(true),
        ],
    )
}

fn gm2_emit(
    e: &mut Emitter<'_>,
    m: crate::knob_types::GmMode,
    r: &RoutedOwned,
) -> Result<(), WindowError> {
    if let Some(w) = r.widths {
        if !gm2pf::widths_supported(w) {
            return Err(WindowError::Unsupported);
        }
    }
    let tmax = r.p / gm2pf::BM + r.et + 1;
    let tab = [
        e.buf(format!("s.L{}.gm.tg", r.l), Dt::I64, &[r.et])?,
        e.buf(format!("s.L{}.gm.tu", r.l), Dt::I64, &[r.et])?,
        e.buf(format!("s.L{}.gm.td", r.l), Dt::I64, &[r.et])?,
    ];
    let k2g = e.buf(format!("s.L{}.gm.k2g", r.l), Dt::I32, &[r.et + 1])?;
    let k2d = e.buf(format!("s.L{}.gm.k2d", r.l), Dt::I32, &[r.et + 1])?;
    if m == crate::knob_types::GmMode::One {
        let p = gm2_plan_of(e, r, "g", 0, 0, false, tmax, gm2pf::BM)?;
        if e.o.gm_gu2 && e.n >= gm2pf::GU2_ROWS {
            let h = gm2_plan_of(
                e,
                r,
                "h",
                0,
                0,
                false,
                r.p / gm2pf::BM2 + r.et + 1,
                gm2pf::BM2,
            )?;
            gm2_gateup(e, r, &tab, &k2g, &h, 0, gm2pf::CFG_GU2)?;
        } else {
            gm2_gateup(e, r, &tab, &k2g, &p, 0, gm2pf::CFG_GU)?;
        }
        return gm2_down(e, r, &tab[2], &k2d, &p, 0);
    }
    let w = r.widths.ok_or(WindowError::NoWidth)?;
    for (dn, &wd) in w.iter().enumerate() {
        let mut j: i64 = 0;
        for kk in 0..32u32 {
            if (wd >> kk) & 1 == 0 {
                continue;
            }
            let tag = if dn == 1 { "d" } else { "g" };
            let p = gm2_plan_of(e, r, tag, j, i64::from(kk), dn == 1, tmax, gm2pf::BM)?;
            if dn == 0 {
                gm2_gateup(e, r, &tab, &k2g, &p, j, gm2pf::CFG_GU)?;
            } else {
                gm2_down(e, r, &tab[2], &k2d, &p, j)?;
            }
            j += 1;
        }
    }
    Ok(())
}

impl<'a> Seg<'a> {
    fn moe_block(&mut self, layer: u32) -> Result<(), WindowError> {
        if self.e.o.image_rows != 0 {
            return self.moe_split(layer);
        }
        let d = i64::from(self.e.cfg.hidden);
        let n = self.e.n;
        let x = self.e.buf("w.out".to_owned(), Dt::Bf16, &[n, d])?;
        let part = self.e.buf("L.moe16".to_owned(), Dt::Bf16, &[n, d])?;
        self.moe_rows(layer, n, &x, "bias", &part, false)
    }

    fn moe_split(&mut self, layer: u32) -> Result<(), WindowError> {
        let d = i64::from(self.e.cfg.hidden);
        let n = self.e.n;
        let ir = self.e.o.image_rows;
        let ni = if ir < 0 { n } else { ir };
        let nt = if ir < 0 { n } else { n - ni };
        let x = self.e.buf("w.out".to_owned(), Dt::Bf16, &[n, d])?;
        let xi = self.e.buf("w.out.img".to_owned(), Dt::Bf16, &[ni, d])?;
        let xt = if nt > 0 {
            self.e.buf("w.out.txt".to_owned(), Dt::Bf16, &[nt, d])?
        } else {
            self.e.empty(Dt::Bf16)?
        };
        self.e
            .glue("image_split", vec![x, xi.clone(), xt.clone()])?;
        let pi = self.e.buf("L.moe16.img".to_owned(), Dt::Bf16, &[ni, d])?;
        self.moe_rows(layer, ni, &xi, "bias_vl", &pi, false)?;
        let mut pt = self.e.empty(Dt::Bf16)?;
        if nt > 0 {
            pt = self.e.buf("L.moe16.txt".to_owned(), Dt::Bf16, &[nt, d])?;
            self.moe_rows(layer, nt, &xt, "bias", &pt, true)?;
        }
        let merged = self.e.buf("L.moe16".to_owned(), Dt::Bf16, &[n, d])?;
        self.e.glue("image_merge", vec![pi, pt, merged])
    }

    #[allow(clippy::too_many_arguments)]
    fn moe_rows(
        &mut self,
        layer: u32,
        n: i64,
        x: &OArg,
        bias: &str,
        part: &OArg,
        again: bool,
    ) -> Result<(), WindowError> {
        let seg_rows = self.e.n;
        self.e.n = n;
        let res = self.moe_rows_inner(layer, n, x, bias, part, again, seg_rows);
        self.e.n = seg_rows;
        res
    }

    #[allow(clippy::too_many_arguments)]
    fn moe_rows_inner(
        &mut self,
        layer: u32,
        n: i64,
        x: &OArg,
        bias: &str,
        part: &OArg,
        again: bool,
        seg_rows: i64,
    ) -> Result<(), WindowError> {
        let d = i64::from(self.e.cfg.hidden);
        let (ex_count, ex_topk) = self.e.cfg.experts_of(layer);
        let topk = i64::from(ex_topk);
        let slots = topk + 1;
        let et = i64::from(ex_count);
        let i_width = crate::partition::share(
            self.e.cfg.expert_width,
            self.e.o.rank as usize,
            self.e.o.world as usize,
        )
        .map_err(|_| WindowError::InvalidBlock)?
        .len as i64;
        let p = n * topk;
        let pick = self.e.buf("L.pick".to_owned(), Dt::I32, &[n, slots])?;
        let wts = self.e.buf("L.wts".to_owned(), Dt::F32, &[n, slots])?;
        let logits = self.e.buf("L.logits".to_owned(), Dt::F32, &[n, et])?;
        let mut c0: i64 = 0;
        while c0 < n {
            let m = block_prefill::ROUTER_CHUNK.min(n - c0);
            let whole = m == n;
            let mut tile: i64 = 16;
            for t in [1i64, 2, 4, 8, 16] {
                if t >= m.min(16) {
                    tile = t;
                    break;
                }
            }
            let cfg: [i64; 2] = if n <= 16 {
                [2, 0]
            } else if m > 16 {
                [8, 2]
            } else {
                [8, 1]
            };
            let xin = if whole {
                x.clone()
            } else {
                rows_of(&self.e, x, Dt::Bf16, c0, m, d)?
            };
            let gate = self
                .e
                .weight(format!("L{layer}.moe.gate"), Dt::Bf16, &[et, d])?;
            let b = self
                .e
                .weight(format!("L{layer}.moe.{bias}"), Dt::F32, &[et])?;
            let pk = if whole {
                pick.clone()
            } else {
                rows_of(&self.e, &pick, Dt::I32, c0, m, slots)?
            };
            let wt = if whole {
                wts.clone()
            } else {
                rows_of(&self.e, &wts, Dt::F32, c0, m, slots)?
            };
            let lg = if whole {
                logits.clone()
            } else {
                rows_of(&self.e, &logits, Dt::F32, c0, m, et)?
            };
            let blank_i32 = self.e.empty(Dt::I32)?;
            let blank_i32b = self.e.empty(Dt::I32)?;
            let list = self.e.tensor(ORole::Empty, Dt::I32, &[0, 1])?;
            self.e.ext(
                "tf_dsv41_router_gemv_v2.route",
                vec![
                    xin,
                    gate,
                    b,
                    pk,
                    wt,
                    lg,
                    self.e.buf("s.router.cnt".to_owned(), Dt::I32, &[128])?,
                    ei(topk),
                    ei(slots),
                    ef(dec(self.e.cfg.routed_scale)),
                    ei(tile),
                    ei(cfg[0]),
                    ei(cfg[1]),
                    eb(true),
                    eb(false),
                    blank_i32,
                    blank_i32b,
                    list,
                    ei(0),
                    eb(false),
                ],
            )?;
            if self.e.o.r1 || self.e.o.r1_sig {
                self.e.append_last(vec![OArg::List(Vec::new())])?;
            }
            c0 += block_prefill::ROUTER_CHUNK;
        }
        let rs: i64 = if n == 1 { slots } else { topk };
        let pk = self.e.view(
            ORole::Buf("L.gm.pick".to_owned()),
            Dt::I32,
            &[n, topk],
            &[rs, 1],
            0,
        )?;
        let w6 = self.e.view(
            ORole::Buf("L.gm.wts".to_owned()),
            Dt::F32,
            &[n, topk],
            &[rs, 1],
            0,
        )?;
        self.e
            .glue("gm_picks", vec![pick, wts, pk.clone(), w6.clone()])?;
        let widths = self.e.w.gm.get(&layer).copied();
        let rows = self.e.o.expert_rows;
        let zb = rows * (topk + 1) * (8 * i_width).max(d);
        let whole_block = self.e.o.pf4k || self.e.o.world > 2;
        if !whole_block && (p * d > zb || p * i_width > rows * (topk + 1) * d) {
            return Err(WindowError::Unsupported);
        }
        let pre = format!("L{layer}.moe");
        let xg = self.e.view(
            ORole::Buf("s.ex.z".to_owned()),
            Dt::F16,
            &[p, d],
            &[d, 1],
            0,
        )?;
        let xu = self.e.view(
            ORole::Buf("s.ex.z".to_owned()),
            Dt::F16,
            &[p, d],
            &[d, 1],
            p * d * 2,
        )?;
        let xd = self.e.view(
            ORole::Buf("s.ex.xg".to_owned()),
            Dt::F16,
            &[p, i_width],
            &[i_width, 1],
            0,
        )?;
        let y = self.e.view(
            ORole::Buf("s.ex.z".to_owned()),
            Dt::F32,
            &[p, d],
            &[d, 1],
            0,
        )?;
        let w1s = self.e.weight(format!("{pre}.w1.suh"), Dt::F16, &[et, d])?;
        let w3s = self.e.weight(format!("{pre}.w3.suh"), Dt::F16, &[et, d])?;
        self.e.ext(
            "tf_dsv41_x3gm_v1.rot",
            vec![
                x.clone(),
                ei(d),
                pk.clone(),
                w1s,
                w3s,
                xg.clone(),
                xu.clone(),
                ei(d),
                ei(topk),
                ei(p),
                ei(2),
            ],
        )?;
        let ticket = self.e.buf(
            "L.gm.ticket".to_owned(),
            Dt::I32,
            &[2 * block_prefill::GM_WIDTHS as i64],
        )?;
        self.e.glue(
            if again {
                "gm_ticket_again"
            } else {
                "gm_ticket"
            },
            vec![ticket.clone()],
        )?;
        let tmax = p / block_prefill::GM_BM + et + 1;
        let lim = dec(self.e.cfg.swiglu_limit);
        if self.e.o.gm_v2 != crate::knob_types::GmMode::Off {
            let r = RoutedOwned {
                l: layer,
                pre: pre.clone(),
                p,
                et,
                d,
                i: i_width,
                pk: pk.clone(),
                xg: xg.clone(),
                xu: xu.clone(),
                xd: xd.clone(),
                y: y.clone(),
                ticket: ticket.clone(),
                limit: lim,
                widths,
            };
            let mode = self.e.o.gm_v2;
            gm2_emit(&mut self.e, mode, &r)?;
        } else {
            for down in 0..2usize {
                let wd = (widths.ok_or(WindowError::NoWidth)?)[down];
                let mut j: i64 = 0;
                for kk in 0..32u32 {
                    if (wd >> kk) & 1 == 0 {
                        continue;
                    }
                    let k2 = i64::from(kk);
                    let tag = if down == 1 { "d" } else { "g" };
                    let plan = [
                        self.e.buf(format!("L.gm.{tag}{j}.order"), Dt::I32, &[p])?,
                        self.e.buf(format!("L.gm.{tag}{j}.pe"), Dt::I32, &[tmax])?,
                        self.e
                            .buf(format!("L.gm.{tag}{j}.poff"), Dt::I32, &[tmax])?,
                        self.e
                            .buf(format!("L.gm.{tag}{j}.pcnt"), Dt::I32, &[tmax])?,
                        self.e.buf(format!("L.gm.{tag}{j}.npass"), Dt::I32, &[1])?,
                    ];
                    self.e.glue(
                        "gm_plan",
                        vec![
                            pk.clone(),
                            plan[0].clone(),
                            plan[1].clone(),
                            plan[2].clone(),
                            plan[3].clone(),
                            plan[4].clone(),
                            ei(k2),
                            eb(down == 1),
                            ei(block_prefill::GM_BM),
                            ei(et),
                        ],
                    )?;
                    let tt = ticket.tensor().ok_or(WindowError::Unsupported)?;
                    let t = self.e.view(
                        tt.role.clone(),
                        Dt::I32,
                        &[1],
                        &[1],
                        (j + if down == 1 {
                            i64::from(block_prefill::GM_WIDTHS)
                        } else {
                            0
                        }) * 4,
                    )?;
                    if down == 0 {
                        let tg = self.e.buf(format!("s.L{layer}.gm.tg"), Dt::I64, &[et])?;
                        let tu = self.e.buf(format!("s.L{layer}.gm.tu"), Dt::I64, &[et])?;
                        let sw1 =
                            self.e
                                .weight(format!("{pre}.w1.svh"), Dt::F16, &[et, i_width])?;
                        let sw3 =
                            self.e
                                .weight(format!("{pre}.w3.svh"), Dt::F16, &[et, i_width])?;
                        let sw2 =
                            self.e
                                .weight(format!("{pre}.w2.suh"), Dt::F16, &[et, i_width])?;
                        self.e.ext(
                            "tf_dsv41_x3gm_v1.gateup",
                            vec![
                                xg.clone(),
                                xu.clone(),
                                tg,
                                tu,
                                plan[0].clone(),
                                plan[1].clone(),
                                plan[2].clone(),
                                plan[3].clone(),
                                plan[4].clone(),
                                t,
                                sw1,
                                sw3,
                                sw2,
                                xd.clone(),
                                ei(d),
                                ei(i_width),
                                ei(k2),
                                eb(false),
                                ei(1),
                                eb(true),
                                ef(lim),
                                eb(true),
                            ],
                        )?;
                    } else {
                        let td = self.e.buf(format!("s.L{layer}.gm.td"), Dt::I64, &[et])?;
                        let sw2 = self.e.weight(format!("{pre}.w2.svh"), Dt::F16, &[et, d])?;
                        self.e.ext(
                            "tf_dsv41_x3gm_v1.down",
                            vec![
                                xd.clone(),
                                td,
                                plan[0].clone(),
                                plan[1].clone(),
                                plan[2].clone(),
                                plan[3].clone(),
                                plan[4].clone(),
                                t,
                                sw2,
                                y.clone(),
                                ei(i_width),
                                ei(d),
                                ei(k2),
                                ei(0),
                                eb(true),
                                eb(true),
                            ],
                        )?;
                    }
                    j += 1;
                }
            }
        }
        let routed = prepare_routed(&mut self.e, &y, &w6, n, d, topk)?;
        let part_is_moe16 = part
            .tensor()
            .is_some_and(|t| t.role == ORole::Buf("L.moe16".to_owned()));
        let k: i64 = if self.e.cfg.shared_experts > 0 && n == seg_rows && part_is_moe16 {
            self.pieces()
        } else {
            1
        };
        if k > 1 {
            let sh = format!("{pre}.shared.0");
            let g = self.e.buf("L.sh.g".to_owned(), Dt::F32, &[n, i_width])?;
            let u = self.e.buf("L.sh.u".to_owned(), Dt::F32, &[n, i_width])?;
            let act = self.e.buf("L.sh.act".to_owned(), Dt::F32, &[n, i_width])?;
            let sy = self.e.buf("L.sh.y".to_owned(), Dt::F32, &[n, d])?;
            let gath = self.recv("moe")?;
            let mut pidx: i64 = 0;
            while pidx < k {
                let r = Self::piece_at(n, k, pidx);
                let m = r[1] - r[0];
                self.e.n = m;
                let xr = rows_of(&self.e, x, Dt::Bf16, r[0], m, d)?;
                let gr = rows_of(&self.e, &g, Dt::F32, r[0], m, i_width)?;
                let ur = rows_of(&self.e, &u, Dt::F32, r[0], m, i_width)?;
                let ar = rows_of(&self.e, &act, Dt::F32, r[0], m, i_width)?;
                let yr = rows_of(&self.e, &sy, Dt::F32, r[0], m, d)?;
                self.proj(
                    &format!("{sh}.w1"),
                    Form::Stored,
                    xr.clone(),
                    d,
                    i_width,
                    &gr,
                )?;
                self.proj(&format!("{sh}.w3"), Form::Stored, xr, d, i_width, &ur)?;
                self.e.glue("swiglu", vec![gr, ur, ar.clone(), ef(lim)])?;
                self.proj(&format!("{sh}.w2"), Form::Stored, ar, i_width, d, &yr)?;
                let part_row = rows_of(&self.e, part, Dt::Bf16, r[0], m, d)?;
                if let Some(rbuf) = &routed {
                    let rbrow = rows_of(&self.e, rbuf, Dt::F32, r[0], m, d)?;
                    finish_moe_output(
                        &mut self.e,
                        Some(&rbrow),
                        &y,
                        &w6,
                        &yr,
                        &part_row,
                        m,
                        d,
                        topk,
                    )?;
                } else {
                    let yrow = rows_of(&self.e, &y, Dt::F32, r[0] * topk, m * topk, d)?;
                    let wrow = rows_of(&self.e, &w6, Dt::F32, r[0], m, topk)?;
                    finish_moe_output(&mut self.e, None, &yrow, &wrow, &yr, &part_row, m, d, topk)?;
                }
                self.e.n = n;
                self.send_piece(part, &gath, r[0], m, pidx, k)?;
                pidx += 1;
            }
            self.sent_moe = true;
            return Ok(());
        }
        if self.e.cfg.shared_experts > 0 {
            let sh = format!("{pre}.shared.0");
            let g = self.e.buf("L.sh.g".to_owned(), Dt::F32, &[n, i_width])?;
            let u = self.e.buf("L.sh.u".to_owned(), Dt::F32, &[n, i_width])?;
            let act = self.e.buf("L.sh.act".to_owned(), Dt::F32, &[n, i_width])?;
            let sy = self.e.buf("L.sh.y".to_owned(), Dt::F32, &[n, d])?;
            self.proj(&format!("{sh}.w1"), Form::Stored, x.clone(), d, i_width, &g)?;
            self.proj(&format!("{sh}.w3"), Form::Stored, x.clone(), d, i_width, &u)?;
            self.e.glue("swiglu", vec![g, u, act.clone(), ef(lim)])?;
            self.proj(&format!("{sh}.w2"), Form::Stored, act, i_width, d, &sy)?;
            finish_moe_output(&mut self.e, routed.as_ref(), &y, &w6, &sy, part, n, d, topk)?;
        } else {
            self.e.glue(
                "moe_sum",
                vec![routed.ok_or(WindowError::Unsupported)?, part.clone()],
            )?;
        }
        Ok(())
    }

    fn engram_pf(&mut self, layer: u32) -> Result<(), WindowError> {
        let n = self.e.n;
        let d = i64::from(self.e.cfg.hidden);
        let k = i64::from(self.e.cfg.hash_cols()) * i64::from(self.e.cfg.engram_head_dim);
        let nn = (i64::from(self.e.cfg.engram_max_ngram) + 1) * d;
        let kv = self.e.buf("L.engram.kv".to_owned(), Dt::Bf16, &[n, nn])?;
        let rws = self.e.buf("L.engram.rows".to_owned(), Dt::Bf16, &[n, k])?;
        self.e
            .glue("engram_rows", vec![rws.clone(), ei(i64::from(layer))])?;
        self.proj(
            &format!("L{layer}.engram.wkv"),
            Form::Strips,
            rws,
            k,
            nn,
            &kv,
        )?;
        let qk = self.e.weight(
            format!("L{layer}.engram.qk"),
            Dt::F32,
            &[i64::from(self.e.cfg.hc_mult), d],
        )?;
        let keep: Option<OArg> = if self.e.o.image_keep {
            let kp = self.e.buf("w.engram.keep".to_owned(), Dt::F32, &[n])?;
            self.e.glue("image_keep", vec![kp.clone()])?;
            Some(kp)
        } else {
            None
        };
        let keep_arg = keep.clone().unwrap_or_else(|| qk.clone());
        let streams = self.e.streams()?;
        let eps = dec(self.e.cfg.eps);
        let clamp = dec(self.e.cfg.engram_gate_clamp);
        self.e.triton(
            "_fuse_dec",
            [n, 1, 1],
            vec![
                ("X", streams),
                ("x_stride", ei(4 * d)),
                ("KV", kv),
                ("kv_stride", ei(nn)),
                ("QK", qk.clone()),
                ("KEEP", keep_arg),
                ("GATE", qk),
                ("eps", ef(eps)),
                ("clamp", ef(clamp)),
                ("sqrt_d", ef((d as f64).sqrt())),
                ("D", ei(d)),
                ("BK", ei(64)),
                ("UB", ei(1024)),
                ("HAS_KEEP", eb(keep.is_some())),
                ("HAS_GATE", eb(false)),
            ],
        )
    }
}

pub(crate) fn prepare_routed(
    e: &mut Emitter<'_>,
    y: &OArg,
    w6: &OArg,
    n: i64,
    d: i64,
    topk: i64,
) -> Result<Option<OArg>, WindowError> {
    if e.cfg.shared_experts > 0 && d % 4 == 0 {
        return Ok(None);
    }
    let routed = e.buf("L.routed".to_owned(), Dt::F32, &[n, d])?;
    e.ext(
        "tensorfold_exl3_experts_v1.combine",
        vec![
            y.clone(),
            w6.clone(),
            routed.clone(),
            ei(n),
            ei(d),
            ei(topk),
        ],
    )?;
    Ok(Some(routed))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn finish_moe_output(
    e: &mut Emitter<'_>,
    routed: Option<&OArg>,
    y: &OArg,
    w6: &OArg,
    sy: &OArg,
    part: &OArg,
    rows: i64,
    d: i64,
    topk: i64,
) -> Result<(), WindowError> {
    if let Some(r) = routed {
        return e.glue("moe_sum", vec![r.clone(), sy.clone(), part.clone()]);
    }
    e.ext(
        "tensorfold_exl3_experts_v1.combine_add",
        vec![
            y.clone(),
            w6.clone(),
            sy.clone(),
            part.clone(),
            ei(rows),
            ei(d),
            ei(topk),
        ],
    )
}

// -- block_prefill_emit.zig --------------------------------------------------------------------------------------

use crate::block_prefill::Keep;
use crate::block_window::{OTensor, hold_deferred_owned};

/// Owns the role strings of `x` under namespace `tag`, keeping roles in `keep`
/// (`block_prefill_emit.zig:128  ownArg`).
#[must_use]
pub fn own_arg_owned(x: &OArg, tag: &str, keep: Option<&Keep>) -> OArg {
    match x {
        OArg::T(t) | OArg::OpaqueTable(t) => {
            let ORole::Buf(r) = &t.role else {
                return x.clone();
            };
            if keep.is_some_and(|k| k.contains(r)) {
                return x.clone();
            }
            let mut u = t.clone();
            u.role = ORole::Buf(block_prefill::own_role(r, tag));
            if matches!(x, OArg::T(_)) {
                OArg::T(u)
            } else {
                OArg::OpaqueTable(u)
            }
        }
        OArg::List(items) => {
            OArg::List(items.iter().map(|y| own_arg_owned(y, tag, keep)).collect())
        }
        _ => x.clone(),
    }
}

/// `ownCalls`: every role in namespace `tag` (`block_prefill_emit.zig:144`).
#[must_use]
pub fn own_calls_owned(cs: &[OCall], tag: &str, keep: Option<&Keep>) -> Vec<OCall> {
    cs.iter()
        .map(|c| {
            let mut x = c.clone();
            x.args = c
                .args
                .iter()
                .map(|y| ONamed {
                    name: y.name.clone(),
                    arg: own_arg_owned(&y.arg, tag, keep),
                })
                .collect();
            x
        })
        .collect()
}

/// `tboRole`'s argument rewrite (`block_prefill_emit.zig:140  tboArg`).
#[must_use]
pub fn tbo_arg_owned(x: &OArg) -> OArg {
    own_arg_owned(x, "b~", None)
}

fn empty_call(name: &str, glue: bool, join: bool, args: Vec<ONamed>) -> OCall {
    OCall {
        triton: false,
        glue,
        begin: Begin::None,
        name: name.to_owned(),
        grid: [1, 1, 1],
        args,
        side: false,
        fork: false,
        join,
        mark: 0,
        wait: 0,
        defer_side: false,
        defer_join: false,
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_part(
    cfg: &Config,
    w: &crate::block::Widths,
    o: Options,
    layers: &[u32],
    n: i64,
    start: i64,
    head: bool,
    part: Part,
) -> Result<Vec<OCall>, WindowError> {
    Ok(emit_marked(cfg, w, o, layers, n, start, head, part, None)?.0)
}

#[allow(clippy::too_many_arguments)]
fn emit_marked(
    cfg: &Config,
    w: &crate::block::Widths,
    o: Options,
    layers: &[u32],
    n: i64,
    start: i64,
    head: bool,
    part: Part,
    marks: Option<Vec<usize>>,
) -> Result<(Vec<OCall>, Option<Vec<usize>>), WindowError> {
    if n < 1 || n > o.prefill_rows || n > block_prefill::rows_cap(&o) {
        return Err(WindowError::Unsupported);
    }
    let win = i64::from(cfg.window);
    let staged = n + win - 1 > 2 * win;
    let stage = block_prefill::stage_rows(&o, cfg).map_err(err)?;
    let ring = if staged { stage } else { 2 * win };
    if ring < n + win - 1 {
        return Err(WindowError::Unsupported);
    }
    let mut e = Emitter::new(cfg, w, o, n, start);
    e.marks = marks;
    let mut s = Seg::new(e, staged, ring, part, None, n <= 16);
    s.run(layers, head)?;
    let marks_out = s.e.marks.take();
    if o.holds_deferred(n) {
        hold_deferred_owned(&mut s.e.out);
    }
    Ok((s.e.out, marks_out))
}

/// Several slots' prompt segments or CED decoder replays in one run
/// (`block_prefill_emit.zig:20  emitMulti`).
#[allow(clippy::too_many_arguments)]
pub fn emit_multi(
    cfg: &Config,
    w: &crate::block::Widths,
    o: Options,
    layers: &[u32],
    spans_in: &[Span],
    part: Part,
) -> Result<Vec<OCall>, WindowError> {
    let (spans, total) = block_prefill::plan_spans(&o, spans_in, part).map_err(err)?;
    let start = spans[0].start;
    let e = Emitter::new(cfg, w, o, total, start);
    let mut s = Seg::new(e, false, 0, part, Some(spans), false);
    s.set_ring()?;
    s.run(layers, false)?;
    Ok(s.e.out)
}

/// CED replay's programs (`block_prefill_emit.zig:72  emitReplay`).
#[allow(clippy::too_many_arguments)]
pub fn emit_replay(
    cfg: &Config,
    w: &crate::block::Widths,
    o: Options,
    layers: &[u32],
    n: i64,
    start: i64,
    part: Part,
) -> Result<Vec<OCall>, WindowError> {
    if layers.is_empty() {
        return Err(WindowError::Unsupported);
    }
    emit_part(cfg, w, o, layers, n, start, part == Part::Whole, part)
}

/// The calls of a prefill segment (`block_prefill_emit.zig:82  emitPrefill`).
#[allow(clippy::too_many_arguments)]
pub fn emit_prefill(
    cfg: &Config,
    w: &crate::block::Widths,
    o: Options,
    layers: &[u32],
    n: i64,
    start: i64,
    head: bool,
) -> Result<Vec<OCall>, WindowError> {
    emit_part(cfg, w, o, layers, n, start, head, Part::Whole)
}

/// TF_DSV41_PF_TBO: two consecutive CED encoder segments as one program on two
/// streams, B half a layer behind A (`block_prefill_emit.zig:162  emitTbo`).
#[allow(clippy::too_many_arguments)]
pub fn emit_tbo(
    cfg: &Config,
    w: &crate::block::Widths,
    o: Options,
    layers: &[u32],
    na: i64,
    nb: i64,
    start: i64,
) -> Result<Vec<OCall>, WindowError> {
    block_prefill::emit_tbo_gate(&o, na, nb, start).map_err(err)?;
    let (pa, ma) = emit_marked(
        cfg,
        w,
        o,
        layers,
        na,
        start,
        false,
        Part::Encoder,
        Some(Vec::new()),
    )?;
    let (pb, mb) = emit_marked(
        cfg,
        w,
        o,
        layers,
        nb,
        start + na,
        false,
        Part::Encoder,
        Some(Vec::new()),
    )?;
    let ma = ma.unwrap_or_default();
    let mb = mb.unwrap_or_default();
    if ma.len() != mb.len() {
        return Err(WindowError::Unsupported);
    }
    let nph = ma.len() + 1;
    let mut out: Vec<OCall> = Vec::new();
    let mut started = false;
    let mut b_engram = false;
    for k in 0..nph {
        let a0 = if k == 0 { 0 } else { ma[k - 1] };
        let a1 = if k < ma.len() { ma[k] } else { pa.len() };
        let b0 = if k == 0 { 0 } else { mb[k - 1] };
        let b1 = if k < mb.len() { mb[k] } else { pb.len() };
        let attn = k % 2 == 0;
        let l = layers[k / 2];
        let first_a = out.len();
        for c in &pa[a0..a1] {
            if c.name == "glue.ced_stash" {
                continue;
            }
            out.push(c.clone());
        }
        if b_engram && attn && out.len() > first_a {
            for c in &pa[a0..a1] {
                if c.name == "glue.engram_rows" {
                    out[first_a].join = true;
                    started = false;
                    b_engram = false;
                    break;
                }
            }
        }
        if attn && cfg.is_kv_source(l) && cfg.compress_ratio(l) == 2 {
            let row = 2 * i64::from(cfg.head_dim);
            let src = OArg::T(OTensor {
                role: ORole::Buf(format!("w.L{l}.proj")),
                dt: Dt::F32,
                shape: vec![1, row],
                stride: vec![row, 1],
                offset: (na - 1) * row * 4,
            });
            let dst = OArg::T(OTensor {
                role: ORole::Buf(format!("s.L{l}.carry")),
                dt: Dt::F32,
                shape: vec![1, row],
                stride: vec![row, 1],
                offset: 0,
            });
            out.push(empty_call(
                "glue.copy_rows",
                true,
                false,
                vec![
                    ONamed {
                        name: String::new(),
                        arg: src,
                    },
                    ONamed {
                        name: String::new(),
                        arg: dst,
                    },
                ],
            ));
        }
        for (j, c) in pb[b0..b1].iter().enumerate() {
            let mut x = c.clone();
            x.args = c
                .args
                .iter()
                .map(|y| ONamed {
                    name: y.name.clone(),
                    arg: tbo_arg_owned(&y.arg),
                })
                .collect();
            x.side = true;
            x.fork = j == 0 && (attn || !started);
            x.join = false;
            x.begin = Begin::None;
            out.push(x);
            started = true;
            if c.name == "glue.engram_rows" {
                b_engram = true;
            }
        }
    }
    out.push(empty_call("glue.tbo_join", true, true, Vec::new()));
    Ok(out)
}
