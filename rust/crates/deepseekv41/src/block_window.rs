//! The DeepSeek-V4.1 decode window as calls: the full host-portable port of
//! `zig/src/families/deepseek_v41/block.zig`'s `Emitter`, `window` and `emit`,
//! together with the call-emission functions of `block_attn.zig`,
//! `block_index.zig`, `block_moe.zig`, `block_prefetch.zig`, `block_wide.zig`
//! and `float_linear.plain` / the pure `dense` planner of
//! `dsv41_kernels` (`cuda/exl3_block_dense.zig`).
//!
//! Nothing here launches a kernel: every function computes the ordered call
//! list (names, grids, argument roles/offsets/scalars, stream flags) the
//! forward would issue. Device driver / fatbin loading remains excluded.
//!
//! Labelled adaptation: upstream carries calls in an arena (`std.ArrayList`
//! with slice-owning arguments); this port returns owned [`OCall`]s mirroring
//! `block_calls.Call` so the emitter can append `r1` tail arguments without a
//! self-referential arena. Shapes/role strings/strides are allocated per
//! call; names and ordering are identical.

use crate::block::Options;
use crate::block_admission;
use crate::block_calls::{Begin, Dt, contiguous};
use crate::block_wide::{CUDA_ROWS, MAX_ROWS, Mode, SPLIT_ROWS, pf_on, router_cfg};
use crate::config::{Config, ConfigError, Mode as LayerMode};
use crate::kernels_shapes;
use crate::partition;

/// Owned role mirroring `block_calls.Role` (`block_calls.zig:9`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ORole {
    Weight(String),
    Buf(String),
    Empty,
}

/// Owned tensor mirroring `block_calls.Tensor` (`block_calls.zig:16`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OTensor {
    pub role: ORole,
    pub dt: Dt,
    pub shape: Vec<i64>,
    pub stride: Vec<i64>,
    pub offset: i64,
}

/// Owned argument mirroring `block_calls.Arg` (`block_calls.zig:25`).
#[derive(Clone, Debug, PartialEq)]
pub enum OArg {
    T(OTensor),
    I(i64),
    F(f64),
    B(bool),
    None,
    List(Vec<OArg>),
    OpaqueTable(OTensor),
}

/// Owned named argument mirroring `block_calls.Named` (`block_calls.zig:36`).
#[derive(Clone, Debug, PartialEq)]
pub struct ONamed {
    pub name: String,
    pub arg: OArg,
}

/// Owned launch mirroring `block_calls.Call` (`block_calls.zig:41`).
#[derive(Clone, Debug, PartialEq)]
pub struct OCall {
    pub triton: bool,
    pub glue: bool,
    pub begin: Begin,
    pub name: String,
    pub grid: [i64; 3],
    pub args: Vec<ONamed>,
    pub side: bool,
    pub fork: bool,
    pub join: bool,
    pub mark: u8,
    pub wait: u8,
    pub defer_side: bool,
    pub defer_join: bool,
}

/// Why a decode window is refused (`block.emit` and its helpers).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WindowError {
    InvalidBlock,
    Unsupported,
    NoWidth,
    LateCoefInvariant,
    CandidateWidth,
    Config(ConfigError),
}

impl WindowError {
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            WindowError::InvalidBlock => "InvalidBlock",
            WindowError::Unsupported => "Unsupported",
            WindowError::NoWidth => "NoWidth",
            WindowError::LateCoefInvariant => "LateCoefInvariant",
            WindowError::CandidateWidth => "CandidateWidth",
            WindowError::Config(e) => e.name(),
        }
    }
}

impl std::fmt::Display for WindowError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

impl std::error::Error for WindowError {}

impl From<ConfigError> for WindowError {
    fn from(e: ConfigError) -> Self {
        WindowError::Config(e)
    }
}

impl From<crate::block_admission::Error> for WindowError {
    fn from(_: crate::block_admission::Error) -> Self {
        WindowError::InvalidBlock
    }
}

/// A dense projection group's weight names, Ks and Ns (`xGroup`/`qGroup`).
pub type GroupNames = (Vec<String>, Vec<i64>, Vec<i64>);

/// One dense projection of a fused group (`block.zig:315 Emitter.Proj`).
#[derive(Clone, Debug)]
pub struct Proj {
    pub w: String,
    pub x: OArg,
    pub y: OArg,
    pub col: usize,
    pub k: usize,
    pub n: usize,
}

/// `r1` RMS_FOLD (`block.zig:318 Emitter.Norm`).
#[derive(Clone, Debug)]
pub struct Norm {
    pub w: OArg,
    pub eps: f64,
}

/// Per-row paging view (`block.zig:456 Emitter.Paging`).
#[derive(Clone, Debug)]
pub struct Paging {
    pub pt: OArg,
    pub psh: i64,
    pub vs: i64,
    pub ss: i64,
}

/// Split KV received rows (`block.zig:463 Emitter.Received`).
#[derive(Clone, Debug)]
pub struct Received {
    pub cv: OArg,
    pub cs: OArg,
    pub tok: OArg,
}

// -- dense EXL3 planner (pure half of cuda/exl3_block_dense.zig) ------------------------------------------------

pub const DENSE_MAX_SEG: usize = 8;
pub const DENSE_ROWS_MAX: usize = 128;

/// `linear.plan`: (K splits, warps a program) (`exl3_block_dense.zig:19`).
#[must_use]
pub fn dense_plan(k: usize, n: usize) -> [usize; 2] {
    let blocks = 192usize;
    let min_tiles = 8usize;
    let kt = k / 16;
    let nb = n / 128;
    let mut sk = 1usize;
    let mut wk = if nb >= 64 { 8 } else { 4 };
    if nb < 64 {
        while nb * sk < blocks && sk < 64 {
            sk *= 2;
        }
    }
    while (wk > 4 || sk > 1) && (kt % (sk * wk) != 0 || kt / (sk * wk) < min_tiles) {
        if wk > 4 {
            wk = 4;
        } else if sk > 1 {
            sk /= 2;
        } else {
            break;
        }
    }
    [sk, wk]
}

/// `dense.strides` (`exl3_block_dense.zig:40`).
#[must_use]
pub fn dense_strides(k: usize, k2: u32) -> [i64; 2] {
    let tw = 4i64 * i64::from(k2);
    [8 * tw, (k as i64 / 16) * 8 * tw]
}

/// One projection as fused_proj / dense3 see it (`exl3_block_dense.zig:51`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DSeg {
    pub k: usize,
    pub n: usize,
    pub k2: u32,
    pub sk: usize,
    pub wk: usize,
    pub out: usize,
    pub col: usize,
}

impl DSeg {
    #[must_use]
    pub fn programs(self) -> usize {
        (self.n / 128) * self.sk
    }
}

/// One launch of a fused group (`exl3_block_dense.zig:66`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DLaunch {
    pub k2: u32,
    pub wk: usize,
    pub segs: [usize; DENSE_MAX_SEG],
    pub count: usize,
    pub programs: usize,
    pub p0: [usize; DENSE_MAX_SEG],
}

/// `fused_proj.Layout` (`exl3_block_dense.zig:78`).
#[derive(Clone, Debug)]
pub struct DLayout {
    pub m: usize,
    pub xh_off: [usize; 64],
    pub z_off: [usize; 64],
    pub c_off: [usize; 64],
    pub xh_total: usize,
    pub z_total: usize,
    pub c_total: usize,
    pub launches: [DLaunch; 16],
    pub n_launches: usize,
}

impl Default for DLayout {
    fn default() -> Self {
        DLayout {
            m: 0,
            xh_off: [0; 64],
            z_off: [0; 64],
            c_off: [0; 64],
            xh_total: 0,
            z_total: 0,
            c_total: 0,
            launches: [DLaunch::default(); 16],
            n_launches: 0,
        }
    }
}

/// `fused_proj.layout` (`exl3_block_dense.zig:90`).
///
/// # Errors
/// `Unsupported` for an out-of-range row count or segment shape, `InvalidBlock`
/// when a group needs more than 64 segments or 16 launches.
pub fn dense_layout(segs: &[DSeg], m: usize) -> Result<DLayout, WindowError> {
    if !(1..=DENSE_ROWS_MAX).contains(&m) || segs.len() > 64 {
        return Err(WindowError::Unsupported);
    }
    let mut lay = DLayout {
        m,
        ..DLayout::default()
    };
    for (i, s) in segs.iter().enumerate() {
        if s.k % 128 != 0
            || s.n % 128 != 0
            || s.sk < 1
            || (s.wk != 4 && s.wk != 8)
            || (s.k / 16) % (s.sk * s.wk) != 0
        {
            return Err(WindowError::Unsupported);
        }
        lay.xh_off[i] = lay.xh_total;
        lay.z_off[i] = lay.z_total;
        lay.c_off[i] = lay.c_total;
        lay.xh_total += m * s.k;
        if s.sk > 1 {
            lay.z_total += s.sk * m * s.n;
        }
        lay.c_total += 8 * (s.n / 128);
    }
    let mut seen: Vec<u32> = Vec::new();
    for s in segs {
        if !seen.contains(&s.k2) {
            seen.push(s.k2);
        }
    }
    for k2 in seen {
        let mut l = DLaunch {
            k2,
            ..DLaunch::default()
        };
        for (i, s) in segs.iter().enumerate() {
            if s.k2 != k2 {
                continue;
            }
            if l.count == DENSE_MAX_SEG {
                if lay.n_launches == lay.launches.len() {
                    return Err(WindowError::Unsupported);
                }
                lay.launches[lay.n_launches] = l;
                lay.n_launches += 1;
                l = DLaunch {
                    k2,
                    ..DLaunch::default()
                };
            }
            l.segs[l.count] = i;
            l.p0[l.count] = l.programs;
            l.count += 1;
            l.programs += s.programs();
            l.wk = l.wk.max(s.wk);
        }
        if lay.n_launches == lay.launches.len() {
            return Err(WindowError::Unsupported);
        }
        lay.launches[lay.n_launches] = l;
        lay.n_launches += 1;
    }
    Ok(lay)
}

// -- owned argument helpers -------------------------------------------------------------------------------------

impl OArg {
    pub(crate) fn tensor(&self) -> Option<&OTensor> {
        match self {
            OArg::T(t) | OArg::OpaqueTable(t) => Some(t),
            _ => None,
        }
    }

    pub(crate) fn role(&self) -> Option<&ORole> {
        self.tensor().map(|t| &t.role)
    }

    #[cfg(test)]
    pub(crate) fn as_i(&self) -> Option<i64> {
        match self {
            OArg::I(v) => Some(*v),
            _ => None,
        }
    }
}

// -- the decode emitter -----------------------------------------------------------------------------------------

pub struct Emitter<'a> {
    pub cfg: &'a Config,
    pub w: &'a crate::block::Widths,
    pub o: Options,
    pub n: i64,
    pub start: i64,
    pub out: Vec<OCall>,
    pub cur: u8,
    pub coef: u8,
    pub begin: Begin,
    pub layer_ratio: u32,
    pub br_side: bool,
    pub br_fork: bool,
    pub br_join: bool,
    pub br_mark: u8,
    pub br_wait: u8,
    pub df_side: bool,
    pub df_join: bool,
    pub df_pending: bool,
    pub df_at: Option<usize>,
    pub row0: i64,
    pub cnt0: i64,
    /// TF_DSV41_PF_TBO (`block_prefill.emitTbo`): call indexes where each
    /// layer's attention and MoE parts start.
    pub marks: Option<Vec<usize>>,
}

impl<'a> Emitter<'a> {
    pub fn new(
        cfg: &'a Config,
        w: &'a crate::block::Widths,
        o: Options,
        n: i64,
        start: i64,
    ) -> Emitter<'a> {
        Emitter {
            cfg,
            w,
            o,
            n,
            start,
            out: Vec::new(),
            cur: 0,
            coef: 0,
            begin: Begin::Window,
            layer_ratio: 0,
            br_side: false,
            br_fork: false,
            br_join: false,
            br_mark: 0,
            br_wait: 0,
            df_side: false,
            df_join: false,
            df_pending: false,
            df_at: None,
            row0: 0,
            cnt0: 0,
            marks: None,
        }
    }

    pub(crate) fn fail(&self, e: crate::block::Error) -> WindowError {
        match e {
            crate::block::Error::NoWidth => WindowError::NoWidth,
            crate::block::Error::NoInstance => WindowError::Unsupported,
            crate::block::Error::InvalidBlock => WindowError::InvalidBlock,
        }
    }

    pub fn end(&self) -> i64 {
        self.start + self.n
    }

    pub(crate) fn tensor(&self, role: ORole, dt: Dt, shape: &[i64]) -> Result<OArg, WindowError> {
        let bytes = crate::buffers::dt_size(dt);
        block_admission::tensor(shape, bytes)?;
        let stride = contiguous(shape);
        Ok(OArg::T(OTensor {
            role,
            dt,
            shape: shape.to_vec(),
            stride,
            offset: 0,
        }))
    }

    pub(crate) fn view(
        &self,
        role: ORole,
        dt: Dt,
        shape: &[i64],
        stride: &[i64],
        offset: i64,
    ) -> Result<OArg, WindowError> {
        let bytes = crate::buffers::dt_size(dt);
        block_admission::view(shape, stride, offset, bytes)?;
        Ok(OArg::T(OTensor {
            role,
            dt,
            shape: shape.to_vec(),
            stride: stride.to_vec(),
            offset,
        }))
    }

    pub(crate) fn buf(&self, name: String, dt: Dt, shape: &[i64]) -> Result<OArg, WindowError> {
        self.tensor(ORole::Buf(name), dt, shape)
    }

    pub(crate) fn weight(&self, name: String, dt: Dt, shape: &[i64]) -> Result<OArg, WindowError> {
        self.tensor(ORole::Weight(name), dt, shape)
    }

    pub(crate) fn empty(&self, dt: Dt) -> Result<OArg, WindowError> {
        self.tensor(ORole::Empty, dt, &[0])
    }

    pub(crate) fn ints(&self, xs: &[i64]) -> OArg {
        OArg::List(xs.iter().map(|&x| OArg::I(x)).collect())
    }

    pub(crate) fn push(&mut self, mut c: OCall) -> Result<(), WindowError> {
        c.begin = self.begin;
        self.begin = Begin::None;
        c.side = self.br_side;
        c.fork = self.br_fork;
        c.join = self.br_join;
        c.mark = self.br_mark;
        c.wait = self.br_wait;
        self.br_fork = false;
        self.br_join = false;
        self.br_mark = 0;
        self.br_wait = 0;
        c.defer_side = self.df_side;
        c.defer_join = self.df_join;
        self.df_side = false;
        self.df_join = false;
        if self.o.coef_late && self.marks.is_none() {
            self.late_coef(&c)?;
        }
        self.out.push(c);
        Ok(())
    }

    pub(crate) fn late_coef(&mut self, x: &OCall) -> Result<(), WindowError> {
        if x.defer_join {
            self.df_at = None;
        }
        if x.defer_side {
            self.df_at = Some(self.out.len());
            return Ok(());
        }
        let Some(at) = self.df_at else {
            return Ok(());
        };
        if !(x.glue && x.name.starts_with("glue.exchange")) {
            return Ok(());
        }
        self.df_at = None;
        if at >= self.out.len() {
            return Err(WindowError::LateCoefInvariant);
        }
        let moved = self.out.remove(at);
        if !(moved.defer_side && moved.begin == Begin::None) {
            return Err(WindowError::LateCoefInvariant);
        }
        self.out.push(moved);
        Ok(())
    }

    pub(crate) fn append_last(&mut self, args: Vec<OArg>) -> Result<(), WindowError> {
        let last = self.out.last_mut().ok_or(WindowError::InvalidBlock)?;
        for arg in args {
            last.args.push(ONamed {
                name: String::new(),
                arg,
            });
        }
        Ok(())
    }

    pub(crate) fn append_last_named(&mut self, name: &str, arg: OArg) -> Result<(), WindowError> {
        let last = self.out.last_mut().ok_or(WindowError::InvalidBlock)?;
        last.args.push(ONamed {
            name: name.to_owned(),
            arg,
        });
        Ok(())
    }

    pub(crate) fn ext(&mut self, name: &str, args: Vec<OArg>) -> Result<(), WindowError> {
        let args = args
            .into_iter()
            .map(|arg| ONamed {
                name: String::new(),
                arg,
            })
            .collect();
        self.push(OCall {
            triton: false,
            glue: false,
            begin: Begin::None,
            name: name.to_owned(),
            grid: [1, 1, 1],
            args,
            side: false,
            fork: false,
            join: false,
            mark: 0,
            wait: 0,
            defer_side: false,
            defer_join: false,
        })
    }

    pub(crate) fn glue(&mut self, name: &str, args: Vec<OArg>) -> Result<(), WindowError> {
        let args = args
            .into_iter()
            .map(|arg| ONamed {
                name: String::new(),
                arg,
            })
            .collect();
        self.push(OCall {
            triton: false,
            glue: true,
            begin: Begin::None,
            name: format!("glue.{name}"),
            grid: [1, 1, 1],
            args,
            side: false,
            fork: false,
            join: false,
            mark: 0,
            wait: 0,
            defer_side: false,
            defer_join: false,
        })
    }

    pub(crate) fn triton(
        &mut self,
        name: &str,
        grid: [i64; 3],
        args: Vec<(&str, OArg)>,
    ) -> Result<(), WindowError> {
        let args = args
            .into_iter()
            .map(|(name, arg)| ONamed {
                name: name.to_owned(),
                arg,
            })
            .collect();
        self.push(OCall {
            triton: true,
            glue: false,
            begin: Begin::None,
            name: name.to_owned(),
            grid,
            args,
            side: false,
            fork: false,
            join: false,
            mark: 0,
            wait: 0,
            defer_side: false,
            defer_join: false,
        })
    }

    pub(crate) fn streams(&self) -> Result<OArg, WindowError> {
        self.buf(
            format!("w.x{}", self.cur),
            Dt::Bf16,
            &[self.n, 4 * i64::from(self.cfg.hidden)],
        )
    }

    pub(crate) fn spare(&self) -> Result<OArg, WindowError> {
        self.buf(
            format!("w.x{}", 1 - self.cur),
            Dt::Bf16,
            &[self.n, 4 * i64::from(self.cfg.hidden)],
        )
    }

    pub(crate) fn words(&self, w: &str, k: i64, n: i64, form: &str) -> Result<OArg, WindowError> {
        let k2 = i64::from(self.w.k2(w).map_err(|e| self.fail(e))?);
        self.buf(
            format!("s.{w}.{form}"),
            Dt::I32,
            &[n / 128, k / 16, 8, 4 * k2],
        )
    }

    pub(crate) fn strips(&self, w: &str, k: i64, n: i64) -> Result<OArg, WindowError> {
        self.words(w, k, n, "T")
    }

    pub(crate) fn trellis_bytes(&self, w: &str, k: i64, n: i64) -> Result<u64, WindowError> {
        let k2 = u64::from(self.w.k2(w).map_err(|e| self.fail(e))?);
        Ok(((k / 16) as u64 * (n / 16) as u64) * 8 * k2 * 2)
    }

    pub(crate) fn fused_norm(
        &mut self,
        tag: &str,
        ps: &[Proj],
        norm: Option<Norm>,
    ) -> Result<(), WindowError> {
        let m = self.n as usize;
        let mut segs = Vec::with_capacity(ps.len());
        for p in ps {
            let pl = dense_plan(p.k, p.n);
            let k2 = self.w.k2(&p.w).map_err(|e| self.fail(e))?;
            segs.push(DSeg {
                k: p.k,
                n: p.n,
                k2,
                sk: pl[0],
                wk: pl[1],
                out: segs.len(),
                col: p.col,
            });
        }
        let lay = dense_layout(&segs, m)?;
        let mut xs = Vec::with_capacity(ps.len());
        let mut suh = Vec::with_capacity(ps.len());
        let mut offs = Vec::with_capacity(ps.len());
        for (p, o) in ps.iter().zip(&lay.xh_off) {
            xs.push(p.x.clone());
            suh.push(self.weight(format!("{}.suh", p.w), Dt::F16, &[p.k as i64])?);
            offs.push(*o as i64);
        }
        let xh = self.buf(format!("L.{tag}.xh"), Dt::F16, &[lay.xh_total as i64])?;
        let mut args = vec![
            OArg::List(xs),
            OArg::List(suh),
            xh.clone(),
            self.ints(&offs),
            OArg::B(false),
        ];
        if let Some(nm) = &norm {
            let ws = vec![nm.w.clone(); ps.len()];
            args.push(OArg::List(ws));
            args.push(OArg::F(nm.eps));
        }
        self.ext("tf_dsv41_x3seg_v3.rot_in", args)?;
        let z = if lay.z_total > 0 {
            self.buf(format!("L.{tag}.z"), Dt::F32, &[lay.z_total as i64])?
        } else {
            OArg::None
        };
        let counters = self.buf(format!("L.{tag}.cnt"), Dt::I32, &[lay.c_total as i64])?;
        for l in &lay.launches[..lay.n_launches] {
            let mut ts = Vec::with_capacity(l.count);
            let mut svh = Vec::with_capacity(l.count);
            let mut ys = Vec::with_capacity(l.count);
            let mut meta = Vec::new();
            for j in 0..l.count {
                let si = l.segs[j];
                let s = segs[si];
                let p = &ps[si];
                ts.push(self.words(&p.w, p.k as i64, p.n as i64, "lanes")?);
                svh.push(self.weight(format!("{}.svh", p.w), Dt::F16, &[p.n as i64])?);
                ys.push(p.y.clone());
                let st = dense_strides(s.k, s.k2);
                meta.extend_from_slice(&[
                    s.k as i64,
                    s.n as i64,
                    s.sk as i64,
                    s.wk as i64,
                    st[0],
                    st[1],
                    lay.xh_off[si] as i64,
                    lay.z_off[si] as i64,
                    lay.c_off[si] as i64,
                    s.col as i64,
                    l.p0[j] as i64,
                ]);
            }
            self.ext(
                "tf_dsv41_dense3_v1.linear",
                vec![
                    xh.clone(),
                    OArg::List(ts),
                    OArg::List(svh),
                    OArg::List(ys),
                    z.clone(),
                    counters.clone(),
                    self.ints(&meta),
                    OArg::I(l.programs as i64),
                    OArg::I(i64::from(l.k2)),
                    OArg::I(l.wk as i64),
                    OArg::I(if l.wk == 8 { 1 } else { 3 }),
                    OArg::B(false),
                ],
            )?;
        }
        Ok(())
    }

    pub(crate) fn fused(&mut self, tag: &str, ps: &[Proj]) -> Result<(), WindowError> {
        self.fused_norm(tag, ps, None)
    }

    pub(crate) fn upstream(
        &mut self,
        w: &str,
        x: OArg,
        k: i64,
        n: i64,
        y: OArg,
    ) -> Result<(), WindowError> {
        let k2 = i64::from(self.w.k2(w).map_err(|e| self.fail(e))?);
        let xh = self.buf(format!("L.{w}.xh"), Dt::F16, &[self.n, k])?;
        self.ext(
            "tensorfold_exl3_linear_v4.rot_in",
            vec![
                x,
                self.weight(format!("{w}.suh"), Dt::F16, &[k])?,
                xh.clone(),
            ],
        )?;
        let pl = dense_plan(k as usize, n as usize);
        let st = dense_strides(k as usize, k2 as u32);
        let t = if n == 128 {
            self.view(
                ORole::Weight(format!("{w}.trellis")),
                Dt::I32,
                &[1, k / 16, 8, 4 * k2],
                &[32 * k2, 32 * k2, 4 * k2, 1],
                0,
            )?
        } else {
            self.strips(w, k, n)?
        };
        if pl[0] != 1 {
            return Err(WindowError::Unsupported);
        }
        self.ext(
            "tensorfold_exl3_linear_v4.linear",
            vec![
                xh,
                t,
                OArg::I(st[0]),
                OArg::I(st[1]),
                self.weight(format!("{w}.svh"), Dt::F16, &[n])?,
                OArg::None,
                y,
                OArg::None,
                self.buf(format!("L.{w}.cnt"), Dt::I32, &[8 * (n / 128)])?,
                OArg::I(k2),
                OArg::I(2),
                OArg::I(pl[0] as i64),
                OArg::I(pl[1] as i64),
            ],
        )
    }

    pub(crate) fn plain(&mut self, p: &Proj) -> Result<(), WindowError> {
        let k = p.k as i64;
        let nn = p.n as i64;
        let y = p.y.tensor().ok_or(WindowError::Unsupported)?.clone();
        let xt = p.x.tensor().ok_or(WindowError::Unsupported)?;
        if y.dt != Dt::Bf16 || y.shape.len() != 2 || xt.shape.len() != 2 {
            return Err(WindowError::Unsupported);
        }
        let stride = y.stride[0];
        let out = self.view(
            y.role.clone(),
            Dt::Bf16,
            &[self.n, nn],
            &[stride, 1],
            y.offset + 2 * p.col as i64,
        )?;
        let x_rs = p.x.tensor().ok_or(WindowError::Unsupported)?.stride[0];
        self.triton(
            "_plain",
            [self.n, nn, 1],
            vec![
                ("X", p.x.clone()),
                ("x_rs", OArg::I(x_rs)),
                (
                    "W",
                    self.weight(format!("{}.plain", p.w), Dt::F32, &[nn, k])?,
                ),
                ("w_rs", OArg::I(k)),
                ("OUT", out),
                ("K", OArg::I(k)),
                ("N", OArg::I(stride)),
                ("BK", OArg::I(crate::float_linear::PLAIN_BK)),
                ("PDL", OArg::B(false)),
                ("BF16", OArg::B(true)),
            ],
        )
    }

    pub(crate) fn x_group(&self, layer: u32) -> Result<GroupNames, WindowError> {
        let d = i64::from(self.cfg.hidden);
        let ratio = self.cfg.compress_ratio(layer);
        let comp: usize = if self.cfg.is_kv_source(layer) {
            if ratio == 2 { 2 } else { 1 }
        } else {
            0
        };
        let names = ["wq_a", "wkv", "comp_wkv", "comp_wgate"];
        let count = 2 + comp;
        let mut ws = Vec::with_capacity(count);
        let mut ns = Vec::with_capacity(count);
        for (i, name) in names.iter().take(count).enumerate() {
            ws.push(format!("L{layer}.attn.{name}"));
            ns.push(i64::from(if i == 0 {
                self.cfg.q_lora
            } else {
                self.cfg.head_dim
            }));
        }
        let ks = vec![d; count];
        Ok((ws, ks, ns))
    }

    pub(crate) fn rank_heads(&self) -> Result<u32, WindowError> {
        Ok(partition::output_share(
            self.cfg.heads,
            self.cfg.o_groups,
            self.o.rank as usize,
            self.o.world as usize,
        )
        .map_err(|_| WindowError::InvalidBlock)?
        .len)
    }

    pub(crate) fn rank_groups(&self) -> Result<u32, WindowError> {
        Ok(partition::output_groups(
            self.cfg.o_groups,
            self.o.rank as usize,
            self.o.world as usize,
        )
        .map_err(|_| WindowError::InvalidBlock)?
        .len)
    }

    pub(crate) fn q_group(&self, layer: u32) -> Result<GroupNames, WindowError> {
        let ix = matches!(self.cfg.mode(layer), LayerMode::Full | LayerMode::Reindex);
        let mut ws = vec![format!("L{layer}.attn.wq_b")];
        let mut ns = vec![i64::from(self.rank_heads()?) * i64::from(self.cfg.head_dim)];
        if ix {
            ws.push(format!("L{layer}.attn.ix_wq_b"));
            ns.push(i64::from(self.cfg.index_heads) * i64::from(self.cfg.index_dim));
        }
        let ks = vec![i64::from(self.cfg.q_lora); ws.len()];
        Ok((ws, ks, ns))
    }

    pub(crate) fn role_of(&self, arg: &OArg) -> Result<ORole, WindowError> {
        arg.role().cloned().ok_or(WindowError::Unsupported)
    }

    pub(crate) fn stride0(&self, arg: &OArg) -> Result<i64, WindowError> {
        arg.tensor()
            .map(|t| t.stride[0])
            .ok_or(WindowError::Unsupported)
    }

    // -- block_attn.zig ----------------------------------------------------------------------------------------

    pub(crate) fn rope(
        &mut self,
        x: &OArg,
        heads: i64,
        dim: i64,
        nope: i64,
    ) -> Result<(), WindowError> {
        let n = self.n;
        let role = self.role_of(x)?;
        let xv = self.view(role, Dt::Bf16, &[n, heads, dim], &[heads * dim, dim, 1], 0)?;
        let cs = self.rope_table()?;
        let pos = self.buf("w.pos64".to_owned(), Dt::I64, &[n])?;
        self.triton(
            "_rope",
            [n, heads / 4, 1],
            vec![
                ("X", xv.clone()),
                ("x_rs", OArg::I(heads * dim)),
                ("x_hs", OArg::I(dim)),
                ("OUT", xv),
                ("o_rs", OArg::I(heads * dim)),
                ("o_hs", OArg::I(dim)),
                ("CS", cs),
                ("cs_rs", OArg::I(64)),
                ("POS", pos),
                ("H", OArg::I(heads)),
                ("NOPE", OArg::I(nope)),
                ("NB", OArg::I(64)),
                ("HALF", OArg::I(32)),
                ("BH", OArg::I(4)),
                ("INV", OArg::B(false)),
                ("COPY", OArg::B(false)),
                ("PDL", OArg::B(false)),
            ],
        )
    }

    pub(crate) fn rope_table(&self) -> Result<OArg, WindowError> {
        let name = if self.layer_ratio > 0 {
            "s.rope.comp"
        } else {
            "s.rope.main"
        };
        self.buf(name.to_owned(), Dt::F32, &[self.o.rope_rows, 64])
    }

    pub(crate) fn pos(&self) -> Result<OArg, WindowError> {
        self.buf("w.pos".to_owned(), Dt::I32, &[1])
    }

    pub(crate) fn kv_store(&mut self, lat: &OArg, src: u32, ratio: i64) -> Result<(), WindowError> {
        let rows = self.pool(src, ratio)?;
        let pg = self.paging(ratio, true)?;
        let cs = self.rope_table()?;
        let pos = self.pos()?;
        let ring = if ratio == 0 {
            2 * i64::from(self.cfg.window)
        } else {
            1
        };
        self.triton(
            "_kv_store",
            [self.n, 1, 1],
            vec![
                ("LAT", lat.clone()),
                ("l_stride", OArg::I(i64::from(self.cfg.head_dim))),
                ("CS", cs),
                ("cs_stride", OArg::I(64)),
                ("V", rows.0),
                ("S", rows.1),
                ("v_stride", OArg::I(pg.vs)),
                ("s_stride", OArg::I(pg.ss)),
                ("POS", pos),
                ("RATIO", OArg::I(ratio)),
                ("RING", OArg::I(ring)),
                ("PT", pg.pt),
                ("PSH", OArg::I(pg.psh)),
                ("SL", OArg::None),
                ("PTS", OArg::I(0)),
                ("ROWS", OArg::B(false)),
                ("PDL", OArg::B(false)),
            ],
        )
    }

    pub(crate) fn paging(&self, ratio: i64, store: bool) -> Result<Paging, WindowError> {
        let Some(p) = self.o.pool else {
            return Ok(Paging {
                pt: OArg::None,
                psh: 0,
                vs: 576,
                ss: 8,
            });
        };
        if ratio == 0 {
            return Ok(Paging {
                pt: OArg::None,
                psh: 0,
                vs: 576,
                ss: 8,
            });
        }
        let tab = if store && p.split {
            "s.kv.ct"
        } else {
            "s.kv.pt"
        };
        Ok(Paging {
            pt: self.buf(tab.to_owned(), Dt::I32, &[p.pts])?,
            psh: crate::block::Pool::shift(ratio),
            vs: crate::block::Pool::ROW_BYTES,
            ss: crate::block::Pool::ROW_BYTES,
        })
    }

    pub(crate) fn pool(&self, layer: u32, ratio: i64) -> Result<(OArg, OArg), WindowError> {
        if ratio > 0 {
            if let Some(p) = self.o.pool {
                let rows = p.comp_pages * (crate::block::Pool::PAGE / ratio);
                let role = ORole::Buf(format!("s.kv.comp.L{layer}"));
                return Ok((
                    self.view(
                        role.clone(),
                        Dt::U8,
                        &[rows, 576],
                        &[crate::block::Pool::ROW_BYTES, 1],
                        0,
                    )?,
                    self.view(
                        role,
                        Dt::U8,
                        &[rows, 8],
                        &[crate::block::Pool::ROW_BYTES, 1],
                        576,
                    )?,
                ));
            }
        }
        let rows: i64 = if ratio == 0 {
            2 * i64::from(self.cfg.window)
        } else {
            self.o.limit / ratio + 1
        };
        let kind = if ratio == 0 { "swa" } else { "comp" };
        Ok((
            self.buf(format!("s.L{layer}.{kind}.v"), Dt::U8, &[rows, 576])?,
            self.buf(format!("s.L{layer}.{kind}.s"), Dt::U8, &[rows, 8])?,
        ))
    }

    pub(crate) fn index_keys(&self, layer: u32) -> Result<OArg, WindowError> {
        let r = i64::from(self.cfg.compress_ratio(layer));
        if let Some(p) = self.o.pool {
            return self.buf(
                format!("s.kv.ik.L{layer}"),
                Dt::U8,
                &[
                    p.ik_pages * (crate::block::Pool::PAGE / r),
                    crate::block::Pool::IK_BYTES,
                ],
            );
        }
        self.buf(
            format!("s.L{layer}.ik"),
            Dt::U8,
            &[self.o.limit / r + 1, i64::from(self.cfg.index_dim) + 4],
        )
    }

    pub(crate) fn received(&self, _src: u32, _ratio: i64) -> Result<Received, WindowError> {
        let p = self.o.pool.ok_or(WindowError::InvalidBlock)?;
        let n = self.n;
        let k = i64::from(self.cfg.index_topk);
        let w = i64::from(self.o.world);
        let sent = if n <= 16 {
            n * k
        } else {
            p.union_cap / ((w + 1) * crate::block::Pool::ROW_BYTES)
        };
        let recv = ORole::Buf("w.kx.recv".to_owned());
        Ok(Received {
            cv: self.view(
                recv.clone(),
                Dt::U8,
                &[w * sent, 576],
                &[crate::block::Pool::ROW_BYTES, 1],
                0,
            )?,
            cs: self.view(
                recv,
                Dt::U8,
                &[w * sent, 8],
                &[crate::block::Pool::ROW_BYTES, 1],
                576,
            )?,
            tok: self.buf("w.kx.tok".to_owned(), Dt::I32, &[n, k])?,
        })
    }

    pub(crate) fn exchange(
        &mut self,
        src: u32,
        ratio: i64,
        sel: &OArg,
    ) -> Result<Received, WindowError> {
        let p = self.o.pool.ok_or(WindowError::InvalidBlock)?;
        let n = self.n;
        let k = i64::from(self.cfg.index_topk);
        let w = i64::from(self.o.world);
        let small = n <= 16 || self.o.rows;
        let sent = if small {
            n * k
        } else {
            p.union_cap / ((w + 1) * crate::block::Pool::ROW_BYTES)
        };
        let recv = self.buf(
            "w.kx.recv".to_owned(),
            Dt::U8,
            &[w * sent, crate::block::Pool::ROW_BYTES],
        )?;
        let tok = self.buf("w.kx.tok".to_owned(), Dt::I32, &[n, k])?;
        let comp = self.buf(
            format!("s.kv.comp.L{src}"),
            Dt::U8,
            &[
                p.comp_pages * (crate::block::Pool::PAGE / ratio),
                crate::block::Pool::ROW_BYTES,
            ],
        )?;
        self.glue(
            if small { "kx_dense" } else { "kx_union" },
            vec![
                sel.clone(),
                comp,
                self.buf("s.kv.ct".to_owned(), Dt::I32, &[p.pts])?,
                self.buf(
                    "w.kx.send".to_owned(),
                    Dt::U8,
                    &[sent, crate::block::Pool::ROW_BYTES],
                )?,
                recv.clone(),
                tok.clone(),
                OArg::I(crate::block::Pool::shift(ratio)),
            ],
        )?;
        let role = self.role_of(&recv)?;
        Ok(Received {
            cv: self.view(
                role.clone(),
                Dt::U8,
                &[w * sent, 576],
                &[crate::block::Pool::ROW_BYTES, 1],
                0,
            )?,
            cs: self.view(
                role,
                Dt::U8,
                &[w * sent, 8],
                &[crate::block::Pool::ROW_BYTES, 1],
                576,
            )?,
            tok,
        })
    }

    pub(crate) fn rms(
        &mut self,
        x: &OArg,
        w: &OArg,
        out: &OArg,
        k: i64,
    ) -> Result<(), WindowError> {
        let inv_k = 1.0 / k as f64;
        let eps = crate::block::dec(self.cfg.eps);
        self.triton(
            "_rms",
            [self.n, 1, 1],
            vec![
                ("X", x.clone()),
                ("x_rs", OArg::I(k)),
                ("W", w.clone()),
                ("OUT", out.clone()),
                ("o_rs", OArg::I(k)),
                ("K", OArg::I(k)),
                ("inv_k", OArg::F(inv_k)),
                ("eps", OArg::F(eps)),
                ("BK", OArg::I(512)),
                ("HAS_W", OArg::B(true)),
                ("NARROW", OArg::B(true)),
                ("PDL", OArg::B(false)),
            ],
        )
    }

    pub(crate) fn kv_norm_store_on(&self) -> bool {
        self.o.kv_norm_store && self.cfg.head_dim == 512 && (1..=64).contains(&self.n)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn norm_store(
        &mut self,
        x: &OArg,
        w: &OArg,
        v: &OArg,
        s: &OArg,
        p: &OArg,
        sl: &OArg,
        ring: i64,
        rows: bool,
    ) -> Result<(), WindowError> {
        let cs = self.rope_table()?;
        let eps = crate::block::dec(self.cfg.eps);
        self.ext(
            "tf_dsv41_kv_glue_v1.norm_store",
            vec![
                x.clone(),
                w.clone(),
                cs,
                v.clone(),
                s.clone(),
                p.clone(),
                sl.clone(),
                OArg::I(512),
                OArg::I(64),
                OArg::I(576),
                OArg::I(8),
                OArg::F(1.0 / 512.0),
                OArg::F(eps),
                OArg::I(ring),
                OArg::B(rows),
            ],
        )
    }

    pub(crate) fn swa_store(
        &mut self,
        layer: u32,
        kv: &OArg,
        kvn: &OArg,
    ) -> Result<(), WindowError> {
        if self.o.r1 && self.kv_norm_store_on() {
            let rows = self.pool(layer, 0)?;
            let norm = self.weight(
                format!("L{layer}.attn.kv_norm"),
                Dt::F32,
                &[i64::from(self.cfg.head_dim)],
            )?;
            let pos = self.pos()?;
            let none = OArg::None;
            let ring = 2 * i64::from(self.cfg.window);
            self.norm_store(kv, &norm, &rows.0, &rows.1, &pos, &none, ring, false)
        } else {
            if self.o.r1 {
                let norm = self.weight(
                    format!("L{layer}.attn.kv_norm"),
                    Dt::F32,
                    &[i64::from(self.cfg.head_dim)],
                )?;
                self.rms(kv, &norm, kvn, i64::from(self.cfg.head_dim))?;
            }
            self.kv_store(kvn, layer, 0)
        }
    }

    pub(crate) fn branching(&self) -> bool {
        self.o.branches && self.n <= self.o.branch_rows
    }

    pub(crate) fn fork(&mut self) {
        if !self.branching() {
            return;
        }
        self.br_fork = true;
        self.br_side = true;
    }

    pub(crate) fn on_main(&mut self) {
        self.br_side = false;
    }

    pub(crate) fn join(&mut self) {
        if !self.branching() {
            return;
        }
        self.br_join = true;
        self.br_side = false;
    }

    pub(crate) fn attention(&mut self, layer: u32) -> Result<(), WindowError> {
        let n = self.n;
        let d = i64::from(self.cfg.hidden);
        let md = self.cfg.mode(layer);
        let ratio = i64::from(self.cfg.compress_ratio(layer));
        let kv_src = self.cfg.kv_source(layer);
        let h = i64::from(self.rank_heads()?);
        let hd = i64::from(self.cfg.head_dim);
        let ih = i64::from(self.cfg.index_heads);
        let id = i64::from(self.cfg.index_dim);
        let x = self.buf("w.out".to_owned(), Dt::Bf16, &[n, d])?;
        let indexer = md == LayerMode::Full || md == LayerMode::Reindex;
        let own_kv = md == LayerMode::Full;
        let iw = self.buf("L.ix_w".to_owned(), Dt::Bf16, &[n, ih])?;
        if indexer {
            self.fork();
        }
        if indexer {
            let x_rs = d;
            let w = self.weight(format!("L{layer}.attn.ix_wp"), Dt::F32, &[ih, d])?;
            self.triton(
                "_plain",
                [n, ih, 1],
                vec![
                    ("X", x.clone()),
                    ("x_rs", OArg::I(x_rs)),
                    ("W", w),
                    ("w_rs", OArg::I(d)),
                    ("OUT", iw.clone()),
                    ("K", OArg::I(d)),
                    ("N", OArg::I(ih)),
                    ("BK", OArg::I(256)),
                    ("PDL", OArg::B(false)),
                    ("BF16", OArg::B(true)),
                ],
            )?;
        }
        self.on_main();
        let (xg_ws, _xg_ks, xg_ns) = self.x_group(layer)?;
        let qa = self.buf(
            "L.qa".to_owned(),
            Dt::Bf16,
            &[n, i64::from(self.cfg.q_lora)],
        )?;
        let kv = self.buf("L.kv".to_owned(), Dt::Bf16, &[n, hd])?;
        let cw = if ratio == 2 { 2 * hd } else { hd };
        let comp = if ratio == 2 {
            self.buf(format!("w.L{layer}.comp"), Dt::Bf16, &[n, cw])?
        } else {
            self.buf("L.comp".to_owned(), Dt::Bf16, &[n, cw])?
        };
        let mut ps: Vec<Proj> = Vec::new();
        for (i, w) in xg_ws.iter().enumerate() {
            let y = match i {
                0 => qa.clone(),
                1 => kv.clone(),
                _ => comp.clone(),
            };
            let p = Proj {
                w: w.clone(),
                x: x.clone(),
                y,
                col: if i == 3 { hd as usize } else { 0 },
                k: d as usize,
                n: xg_ns[i] as usize,
            };
            if self.w.plain(w) {
                self.plain(&p)?;
            } else {
                ps.push(p);
            }
        }
        if !ps.is_empty() {
            self.fused("x", &ps)?;
        }
        let qn = self.buf(
            "L.qn".to_owned(),
            Dt::Bf16,
            &[n, i64::from(self.cfg.q_lora)],
        )?;
        let kvn = self.buf("L.kvn".to_owned(), Dt::Bf16, &[n, hd])?;
        let qnorm = if self.o.r1 {
            Some(Norm {
                w: self.weight(
                    format!("L{layer}.attn.q_norm"),
                    Dt::F32,
                    &[i64::from(self.cfg.q_lora)],
                )?,
                eps: crate::block::dec(self.cfg.eps),
            })
        } else {
            None
        };
        if !self.o.r1 {
            let wa = self.weight(
                format!("L{layer}.attn.q_norm"),
                Dt::F32,
                &[i64::from(self.cfg.q_lora)],
            )?;
            let wb = self.weight(format!("L{layer}.attn.kv_norm"), Dt::F32, &[hd])?;
            let inv_ka = 1.0 / f64::from(self.cfg.q_lora);
            let inv_kb = 1.0 / hd as f64;
            let eps = crate::block::dec(self.cfg.eps);
            self.triton(
                "_rms2",
                [n, 2, 1],
                vec![
                    ("XA", qa.clone()),
                    ("xa_rs", OArg::I(i64::from(self.cfg.q_lora))),
                    ("WA", wa),
                    ("OA", qn.clone()),
                    ("oa_rs", OArg::I(i64::from(self.cfg.q_lora))),
                    ("KA", OArg::I(i64::from(self.cfg.q_lora))),
                    ("inv_ka", OArg::F(inv_ka)),
                    ("XB", kv.clone()),
                    ("xb_rs", OArg::I(hd)),
                    ("WB", wb),
                    ("OB", kvn.clone()),
                    ("ob_rs", OArg::I(hd)),
                    ("KB", OArg::I(hd)),
                    ("inv_kb", OArg::F(inv_kb)),
                    ("eps", OArg::F(eps)),
                    ("BK", OArg::I(512)),
                    ("NARROW", OArg::B(true)),
                    ("PDL", OArg::B(false)),
                ],
            )?;
        }
        if !indexer {
            self.fork();
            self.swa_store(layer, &kv, &kvn)?;
            self.on_main();
        }
        if indexer {
            self.fork();
        }
        if own_kv {
            let lat = self.buf("L.lat".to_owned(), Dt::Bf16, &[n, hd])?;
            let w = self.weight(format!("L{layer}.attn.comp_norm"), Dt::F32, &[hd])?;
            let pos = self.pos()?;
            let eps = crate::block::dec(self.cfg.eps);
            let carry = if ratio == 2 {
                self.buf(format!("s.L{layer}.carry"), Dt::F32, &[1, cw])?
            } else {
                OArg::None
            };
            self.triton(
                "_pool_norm",
                [n, 1, 1],
                vec![
                    ("BUF", comp.clone()),
                    ("b_stride", OArg::I(cw)),
                    ("W", w),
                    ("LAT", lat.clone()),
                    ("POS", pos),
                    ("n", OArg::I(n)),
                    ("EPS", OArg::F(eps)),
                    ("RATIO", OArg::I(ratio)),
                    ("SL", OArg::None),
                    ("PREV", OArg::None),
                    ("OFF", OArg::I(if ratio == 2 { 1 } else { 0 })),
                    ("ROWS", OArg::B(false)),
                    ("PDL", OArg::B(false)),
                    ("CARRY", carry),
                    ("c_stride", OArg::I(if ratio == 2 { cw } else { 0 })),
                    ("SPLIT", OArg::B(ratio == 2)),
                ],
            )?;
            self.kv_store(&lat, layer, ratio)?;
            let kp = self.buf("L.ix_k".to_owned(), Dt::Bf16, &[n, id])?;
            let ix_wk = format!("L{layer}.attn.ix_wk");
            if self.w.plain(&ix_wk) {
                let p = Proj {
                    w: ix_wk.clone(),
                    x: lat,
                    y: kp.clone(),
                    col: 0,
                    k: hd as usize,
                    n: id as usize,
                };
                self.plain(&p)?;
            } else {
                self.upstream(&ix_wk, lat, hd, id, kp.clone())?;
            }
            let kpg = self.paging(ratio, false)?;
            let w2 = self.weight(format!("L{layer}.attn.ix_knorm"), Dt::F32, &[id])?;
            let cs = self.rope_table()?;
            let ik = self.index_keys(layer)?;
            let pos2 = self.pos()?;
            let eps2 = crate::block::dec(self.cfg.eps);
            self.triton(
                "_index_k",
                [n, 1, 1],
                vec![
                    ("KP", kp),
                    ("k_stride", OArg::I(id)),
                    ("W", w2),
                    ("CS", cs),
                    ("cs_stride", OArg::I(64)),
                    ("IK", ik),
                    ("POS", pos2),
                    ("EPS", OArg::F(eps2)),
                    ("RATIO", OArg::I(ratio)),
                    ("PT", kpg.pt),
                    ("PSH", OArg::I(kpg.psh)),
                    ("KFP8", OArg::B(true)),
                    ("SL", OArg::None),
                    ("PTS", OArg::I(0)),
                    ("ROWS", OArg::B(false)),
                    ("PDL", OArg::B(false)),
                ],
            )?;
        }
        if indexer {
            let qin = if self.o.r1 { qa.clone() } else { qn.clone() };
            self.index(layer, &qin, &iw, qnorm.clone())?;
        }
        let early: Option<Received> = if let Some(pv) = self.o.pool {
            if indexer && pv.split && pv.early && (n <= 16 || self.o.rows) {
                let src = kv_src.ok_or(WindowError::InvalidBlock)?;
                let sr = i64::from(self.cfg.compress_ratio(src));
                let sel = self.selection(layer)?;
                Some(self.exchange(src, sr, &sel[0])?)
            } else {
                None
            }
        } else {
            None
        };
        self.on_main();
        let q = self.buf("L.q".to_owned(), Dt::Bf16, &[n, h * hd])?;
        let qwin = if self.o.r1 { qa.clone() } else { qn.clone() };
        let pq = Proj {
            w: format!("L{layer}.attn.wq_b"),
            x: qwin,
            y: q.clone(),
            col: 0,
            k: i64::from(self.cfg.q_lora) as usize,
            n: (h * hd) as usize,
        };
        self.fused_norm("q", &[pq], qnorm.clone())?;
        self.prefetch_o(layer)?;
        if !self.o.r1 {
            self.rope(&q, h, hd, hd - 64)?;
        }
        if indexer {
            self.swa_store(layer, &kv, &kvn)?;
        }
        self.join();
        let o = self.buf("L.o".to_owned(), Dt::Bf16, &[n, h, hd])?;
        let swa = self.pool(layer, 0)?;
        let mut cv = self.empty(Dt::U8)?;
        let mut cs = self.empty(Dt::U8)?;
        let mut tok = self.empty(Dt::I32)?;
        let mut cnt = self.empty(Dt::I32)?;
        let mut apg = Paging {
            pt: self.empty(Dt::I32)?,
            psh: 0,
            vs: 0,
            ss: 0,
        };
        if ratio > 0 {
            let src = kv_src.ok_or(WindowError::InvalidBlock)?;
            let src_ratio = i64::from(self.cfg.compress_ratio(src));
            let sel_src = self
                .cfg
                .index_source(layer)
                .ok_or(WindowError::InvalidBlock)?;
            let sel = self.selection(sel_src)?;
            cnt = sel[1].clone();
            let split = self.o.pool.is_some_and(|p| p.split);
            if split {
                let got = if let Some(got) = early {
                    got
                } else if indexer {
                    self.exchange(src, src_ratio, &sel[0])?
                } else {
                    self.received(src, src_ratio)?
                };
                cv = got.cv;
                cs = got.cs;
                tok = got.tok;
            } else {
                let p = self.pool(src, src_ratio)?;
                cv = p.0;
                cs = p.1;
                tok = sel[0].clone();
                if self.o.pool.is_some() {
                    let pg = self.paging(src_ratio, false)?;
                    apg = Paging {
                        pt: pg.pt,
                        psh: pg.psh,
                        vs: 0,
                        ss: 0,
                    };
                }
            }
        }
        let rows_scr = n * 5 * kernels_shapes::attn::scratch_heads(h);
        let qrole = self.role_of(&q)?;
        let qv = self.view(qrole, Dt::Bf16, &[n, h, hd], &[h * hd, hd, 1], 0)?;
        let lo = self.buf("w.lo".to_owned(), Dt::I32, &[n])?;
        let empty_i32 = self.empty(Dt::I32)?;
        let pos = self.pos()?;
        let empty_i64 = self.empty(Dt::I64)?;
        let sink = self.weight(format!("L{layer}.attn.sink"), Dt::F32, &[h])?;
        let rope_tab = self.rope_table()?;
        let po = self.buf("s.attn.po".to_owned(), Dt::F32, &[rows_scr * 512])?;
        let pm = self.buf("s.attn.pm".to_owned(), Dt::F32, &[rows_scr])?;
        let pl = self.buf("s.attn.pl".to_owned(), Dt::F32, &[rows_scr])?;
        let ticket = self.buf("s.attn.ticket".to_owned(), Dt::I32, &[self.ticket_len()])?;
        let ring = 2 * i64::from(self.cfg.window);
        let psh = apg.psh;
        let apg_pt = apg.pt.clone();
        self.ext(
            "tf_dsv41_attn_cuda_v1.attn",
            vec![
                qv,
                cv,
                cs,
                tok,
                cnt,
                swa.0,
                swa.1,
                lo,
                empty_i32,
                pos,
                empty_i64,
                apg_pt,
                sink,
                rope_tab,
                po,
                pm,
                pl,
                o.clone(),
                ticket,
                OArg::I(ring),
                OArg::I(psh),
                OArg::I(0),
                OArg::I(4),
            ],
        )?;
        if self.o.r1 {
            self.append_last(vec![OArg::I(attn_split(n)), OArg::I(1)])?;
        } else if self.o.r1_sig {
            self.append_last(vec![OArg::I(0), OArg::I(0)])?;
        }
        let g = self.rank_groups()? as i64;
        let gk = (h * hd) / g;
        let oa = self.buf(
            "L.oa".to_owned(),
            Dt::Bf16,
            &[n, g * i64::from(self.cfg.o_lora)],
        )?;
        let mut po_list = Vec::with_capacity(g as usize);
        for i in 0..g {
            let orole = self.role_of(&o)?;
            po_list.push(Proj {
                w: format!("L{layer}.attn.wo_a.{i}"),
                x: self.view(orole, Dt::Bf16, &[n, gk], &[h * hd, 1], i * gk * 2)?,
                y: oa.clone(),
                col: (i * i64::from(self.cfg.o_lora)) as usize,
                k: gk as usize,
                n: self.cfg.o_lora as usize,
            });
        }
        self.fused("o", &po_list)?;
        let part = self.buf("L.part".to_owned(), Dt::Bf16, &[n, d])?;
        let wob = Proj {
            w: format!("L{layer}.attn.wo_b"),
            x: oa,
            y: part,
            col: 0,
            k: (g * i64::from(self.cfg.o_lora)) as usize,
            n: d as usize,
        };
        self.fused("wo_b", &[wob])
    }

    // -- block_index.zig ----------------------------------------------------------------------------------------

    pub(crate) fn selection(&self, src: u32) -> Result<[OArg; 2], WindowError> {
        let k = i64::from(self.cfg.index_topk);
        Ok([
            self.view(
                ORole::Buf(format!("w.sel{src}")),
                Dt::I32,
                &[self.n, k],
                &[k, 1],
                self.row0 * k * 4,
            )?,
            self.view(
                ORole::Buf(format!("w.cnt{src}")),
                Dt::I32,
                &[self.n],
                &[1],
                self.cnt0 * 4,
            )?,
        ])
    }

    pub(crate) fn ticket_len(&self) -> i64 {
        if self.o.r1 || self.o.r1_sig {
            1024
        } else {
            256
        }
    }

    pub(crate) fn index(
        &mut self,
        layer: u32,
        qn: &OArg,
        iw: &OArg,
        qnorm: Option<Norm>,
    ) -> Result<(), WindowError> {
        let n = self.n;
        let ih = i64::from(self.cfg.index_heads);
        let id = i64::from(self.cfg.index_dim);
        let qi = self.buf("L.qi".to_owned(), Dt::Bf16, &[n, ih * id])?;
        let wq = format!("L{layer}.attn.ix_wq_b");
        if self.w.plain(&wq) {
            let mut x = qn.clone();
            if let Some(nm) = &qnorm {
                x = self.buf(
                    "L.qn".to_owned(),
                    Dt::Bf16,
                    &[n, i64::from(self.cfg.q_lora)],
                )?;
                self.rms(qn, &nm.w, &x, i64::from(self.cfg.q_lora))?;
            }
            let p = Proj {
                w: wq.clone(),
                x,
                y: qi.clone(),
                col: 0,
                k: self.cfg.q_lora as usize,
                n: (ih * id) as usize,
            };
            self.plain(&p)?;
        } else {
            let p = Proj {
                w: wq.clone(),
                x: qn.clone(),
                y: qi.clone(),
                col: 0,
                k: self.cfg.q_lora as usize,
                n: (ih * id) as usize,
            };
            self.fused_norm("qi", &[p], qnorm)?;
        }
        self.rope(&qi, ih, id, id - 64)?;
        let reindex = self.cfg.mode(layer) == LayerMode::Reindex;
        let src = if reindex {
            self.cfg.kv_source(layer).ok_or(WindowError::InvalidBlock)?
        } else {
            layer
        };
        let ratio = i64::from(self.cfg.compress_ratio(src));
        let cbs = i64::from(self.cfg.candidate_block_size);
        let nk: i64 = if reindex {
            i64::from(self.cfg.candidate_blocks) * cbs
        } else {
            self.end() / ratio
        };
        let cand = self.buf(
            "w.cand".to_owned(),
            Dt::I32,
            &[n, i64::from(self.cfg.candidate_blocks)],
        )?;
        if reindex {
            if n * nk * 16 > self.o.index_budget {
                return Err(WindowError::Unsupported);
            }
        } else {
            let nvis = nk.max(1);
            if !self.o.rows
                && n > 16
                && nvis >= crate::block_prefill::STREAM_MIN
                && !self.cfg.is_candidate_source(layer)
                && self.cfg.index_topk.count_ones() == 1
            {
                return Err(WindowError::Unsupported);
            }
            if n * nvis * 12 > self.o.index_budget {
                self.blocked(layer, &qi, iw, src, ratio, nvis)?;
                return Ok(());
            }
        }
        let sc = self.buf("L.scores".to_owned(), Dt::F32, &[n, nk])?;
        let pos = self.pos()?;
        let cand_arg = if reindex { Some(cand.clone()) } else { None };
        self.score_rows(&qi, iw, src, ratio, 0, n, &pos, nk, &sc, cand_arg.as_ref())?;
        self.topk_of(layer, &sc, &cand, nk, ratio, self.o.index_bound)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn score_rows(
        &mut self,
        qi: &OArg,
        iw: &OArg,
        src: u32,
        ratio: i64,
        a: i64,
        rows: i64,
        p: &OArg,
        nk: i64,
        out: &OArg,
        cand: Option<&OArg>,
    ) -> Result<(), WindowError> {
        let ih = i64::from(self.cfg.index_heads);
        let id = i64::from(self.cfg.index_dim);
        let cbs = i64::from(self.cfg.candidate_block_size);
        let spg = self.paging(ratio, false)?;
        let qr = self.role_of(qi)?;
        let wr = self.role_of(iw)?;
        let qv = self.view(
            qr,
            Dt::Bf16,
            &[rows, ih, id],
            &[ih * id, id, 1],
            a * ih * id * 2,
        )?;
        let wv = self.view(wr, Dt::Bf16, &[rows, ih], &[ih, 1], a * ih * 2)?;
        let ik = self.index_keys(src)?;
        let keys = cand.unwrap_or(out).clone();
        let ws = 1.0 / (ih as f64).sqrt();
        let scale = 1.0 / (id as f64).sqrt();
        let name = if self.o.index_bound && cand.is_none() {
            "_scores_b"
        } else {
            "_scores"
        };
        self.triton(
            name,
            [rows, cdiv(nk, 64), 1],
            vec![
                ("QI", qv),
                ("W", wv),
                ("w_stride", OArg::I(ih)),
                ("IK", ik),
                ("OUT", out.clone()),
                ("POS", p.clone()),
                ("KEYS", keys),
                (
                    "k_stride",
                    OArg::I(if cand.is_some() {
                        i64::from(self.cfg.candidate_blocks)
                    } else {
                        nk
                    }),
                ),
                ("NK", OArg::I(nk)),
                ("o_stride", OArg::I(nk)),
                ("RATIO", OArg::I(ratio)),
                ("H", OArg::I(ih)),
                ("D", OArg::I(id)),
                ("BP", OArg::I(64)),
                ("WS", OArg::F(ws)),
                ("SCALE", OArg::F(scale)),
                ("GATHER", OArg::B(cand.is_some())),
                ("PT", spg.pt),
                ("PSH", OArg::I(spg.psh)),
                ("KFP8", OArg::B(true)),
                ("SL", OArg::None),
                ("PTS", OArg::I(0)),
                ("ROWS", OArg::B(false)),
                ("CBS", OArg::I(if cand.is_some() { cbs } else { 0 })),
            ],
        )
    }

    pub(crate) fn blocked(
        &mut self,
        layer: u32,
        qi: &OArg,
        iw: &OArg,
        src: u32,
        ratio: i64,
        nvis: i64,
    ) -> Result<(), WindowError> {
        let n = self.n;
        let k = i64::from(self.cfg.index_topk);
        let cb = i64::from(self.cfg.candidate_blocks);
        let cbs = i64::from(self.cfg.candidate_block_size);
        let sel = self.selection(layer)?;
        let cand_src = self.cfg.is_candidate_source(layer);
        let cand = self.buf("w.cand".to_owned(), Dt::I32, &[n, cb])?;
        let st = if n > 16 {
            16.max(self.o.index_budget / (nvis * 12))
        } else {
            n
        };
        let mut a = 0i64;
        let mut j = 0usize;
        while a < n {
            let rows = st.min(n - a);
            let p = if st >= n {
                self.pos()?
            } else {
                self.block_pos(j, a, rows)?
            };
            let nk = if st >= n || self.o.rows {
                nvis
            } else {
                ((self.start + a + rows) / ratio).max(1)
            };
            let sc = self.buf("L.scores".to_owned(), Dt::F32, &[rows, nk])?;
            self.score_rows(qi, iw, src, ratio, a, rows, &p, nk, &sc, None)?;
            let keys = self.buf("L.ix.keys".to_owned(), Dt::I64, &[rows, nk])?;
            self.triton(
                "_keys",
                [rows, cdiv(nk, 1024), 1],
                vec![
                    ("S", sc.clone()),
                    ("s_stride", OArg::I(nk)),
                    ("K", keys.clone()),
                    ("k_stride", OArg::I(nk)),
                    ("POSN", sc.clone()),
                    ("p_stride", OArg::I(nk)),
                    ("NK", OArg::I(nk)),
                    ("BLOCK", OArg::I(1024)),
                    ("GATHER", OArg::B(false)),
                ],
            )?;
            let sel_role = self.role_of(&sel[0])?;
            let selv = self.view(sel_role, Dt::I32, &[rows, k], &[k, 1], a * k * 4)?;
            self.glue("topk", vec![keys, selv, OArg::I(k)])?;
            if cand_src {
                let nb = cdiv(nk, cbs);
                let bk = self.buf("L.ix.bkeys".to_owned(), Dt::I64, &[rows, nb])?;
                self.triton(
                    "_block_keys",
                    [rows, cdiv(nb, 256), 1],
                    vec![
                        ("S", sc),
                        ("s_stride", OArg::I(nk)),
                        ("K", bk.clone()),
                        ("k_stride", OArg::I(nb)),
                        ("POS", p),
                        ("NB", OArg::I(nb)),
                        ("RATIO", OArg::I(ratio)),
                        ("BS", OArg::I(cbs)),
                        ("TB", OArg::I(256)),
                        ("ROWS", OArg::B(false)),
                    ],
                )?;
                let cr = self.role_of(&cand)?;
                let cv = self.view(cr, Dt::I32, &[rows, cb], &[cb, 1], a * cb * 4)?;
                self.glue("topk", vec![bk, cv, OArg::I(cb)])?;
            }
            a += st;
            j += 1;
        }
        let pos64 = self.buf("w.pos64".to_owned(), Dt::I64, &[n])?;
        self.glue(
            "counts",
            vec![sel[0].clone(), sel[1].clone(), pos64, OArg::I(ratio)],
        )
    }

    pub(crate) fn block_pos(&mut self, j: usize, a: i64, rows: i64) -> Result<OArg, WindowError> {
        let p = self.buf(format!("L.ix.pos{j}"), Dt::I32, &[1])?;
        self.glue(
            "block_pos",
            vec![
                p.clone(),
                OArg::I(self.start + a),
                OArg::I(a),
                OArg::I(rows),
            ],
        )?;
        Ok(p)
    }

    pub(crate) fn topk_of(
        &mut self,
        layer: u32,
        scores: &OArg,
        cand: &OArg,
        nk: i64,
        ratio: i64,
        bound: bool,
    ) -> Result<(), WindowError> {
        let n = self.n;
        let dtopk = if bound { "_dtopk_b" } else { "_dtopk" };
        let reindex = self.cfg.mode(layer) == LayerMode::Reindex;
        let topk_ext = if bound && !reindex {
            "tf_dsv41_topk_b_v1.topk"
        } else {
            "tf_dsv41_attn_cuda_v1.topk"
        };
        let cbs = i64::from(self.cfg.candidate_block_size);
        let sel = self.selection(layer)?;
        let k = i64::from(self.cfg.index_topk);
        let pl = topk_plan(nk, None);
        if pl[1] > TOPK_MAX_EPT {
            if reindex {
                return Err(WindowError::Unsupported);
            }
            let s_stride = self.stride0(scores)?;
            let pos = self.pos()?;
            self.triton(
                dtopk,
                [n, 1, 1],
                vec![
                    ("S", scores.clone()),
                    ("s_stride", OArg::I(s_stride)),
                    ("P", scores.clone()),
                    ("p_stride", OArg::I(0)),
                    ("POS", pos),
                    ("NK", OArg::I(nk)),
                    ("OUT", sel[0].clone()),
                    ("o_stride", OArg::I(k)),
                    ("CNT", sel[1].clone()),
                    ("RATIO", OArg::I(ratio)),
                    ("K", OArg::I(k)),
                    ("MODE", OArg::I(0)),
                    ("ROWS", OArg::B(false)),
                    ("T", OArg::I(4096)),
                    ("BS", OArg::I(8)),
                    ("RB", OArg::I(8)),
                    ("NPASS", OArg::I(8)),
                    ("SORT", OArg::B(false)),
                    ("COUNT", OArg::B(true)),
                    ("KP", OArg::I(ceil_pow2(k))),
                ],
            )?;
            if !self.cfg.is_candidate_source(layer) {
                return Ok(());
            }
            let nb = cdiv(nk, cbs);
            let bp = topk_plan(nb, None);
            if bp[1] > TOPK_MAX_EPT {
                let cb = i64::from(self.cfg.candidate_blocks);
                let pos = self.pos()?;
                let cstride = self.stride0(cand)?;
                return self.triton(
                    dtopk,
                    [n, 1, 1],
                    vec![
                        ("S", scores.clone()),
                        ("s_stride", OArg::I(s_stride)),
                        ("P", scores.clone()),
                        ("p_stride", OArg::I(0)),
                        ("POS", pos),
                        ("NK", OArg::I(nb)),
                        ("OUT", cand.clone()),
                        ("o_stride", OArg::I(cstride)),
                        ("CNT", cand.clone()),
                        ("RATIO", OArg::I(ratio)),
                        ("K", OArg::I(cb)),
                        ("MODE", OArg::I(2)),
                        ("ROWS", OArg::B(false)),
                        ("T", OArg::I(4096)),
                        ("BS", OArg::I(cbs)),
                        ("RB", OArg::I(8)),
                        ("NPASS", OArg::I(8)),
                        ("SORT", OArg::B(false)),
                        ("COUNT", OArg::B(false)),
                        ("KP", OArg::I(ceil_pow2(cb))),
                    ],
                );
            }
            let cr = self.role_of(cand)?;
            let cv = self.view(
                cr,
                Dt::I32,
                &[0],
                &[i64::from(self.cfg.candidate_blocks)],
                0,
            )?;
            let job = [
                scores.clone(),
                self.empty(Dt::I32)?,
                cand.clone(),
                cv,
                OArg::I(nb),
                OArg::I(i64::from(self.cfg.candidate_blocks)),
                OArg::I(2),
                OArg::I(bp[1]),
            ];
            let mut one: Vec<OArg> = Vec::new();
            one.extend(job.iter().cloned());
            one.extend(job.iter().cloned());
            one.extend([
                OArg::I(1),
                self.pos()?,
                OArg::I(ratio),
                OArg::I(cbs),
                OArg::I(n),
                OArg::I(bp[0]),
            ]);
            return self.ext(topk_ext, one);
        }
        let reindex_or_empty = if reindex {
            cand.clone()
        } else {
            self.empty(Dt::I32)?
        };
        let jobs0 = [
            scores.clone(),
            reindex_or_empty,
            sel[0].clone(),
            sel[1].clone(),
            OArg::I(nk),
            OArg::I(k),
            OArg::I(if reindex { 3 } else { 0 }),
            OArg::I(pl[1]),
        ];
        let blocks = self.cfg.is_candidate_source(layer);
        let jobs1 = if blocks {
            let nb = cdiv(nk, cbs);
            let cr = self.role_of(cand)?;
            let cv = self.view(
                cr,
                Dt::I32,
                &[0],
                &[i64::from(self.cfg.candidate_blocks)],
                0,
            )?;
            [
                scores.clone(),
                self.empty(Dt::I32)?,
                cand.clone(),
                cv,
                OArg::I(nb),
                OArg::I(i64::from(self.cfg.candidate_blocks)),
                OArg::I(2),
                OArg::I(topk_plan(nb, Some(pl[0]))[1]),
            ]
        } else {
            jobs0.clone()
        };
        let mut args: Vec<OArg> = Vec::new();
        args.extend(jobs0.iter().cloned());
        args.extend(jobs1.iter().cloned());
        args.extend([
            OArg::I(if blocks { 2 } else { 1 }),
            self.pos()?,
            OArg::I(ratio),
            OArg::I(if blocks || reindex { cbs } else { 1 }),
            OArg::I(n),
            OArg::I(pl[0]),
        ]);
        self.ext(topk_ext, args)
    }
}

const TOPK_MAX_EPT: i64 = 31;

fn ceil_pow2(k: i64) -> i64 {
    if k <= 1 {
        1
    } else {
        (k as u64).next_power_of_two() as i64
    }
}

fn topk_plan(nk: i64, cl_in: Option<i64>) -> [i64; 2] {
    let cl = cl_in.unwrap_or_else(|| 1.max(8.min(cdiv(nk, 4096))));
    let mut ept = 1.max(cdiv(nk, cl * 512));
    ept += 1 - ept.rem_euclid(2);
    [cl, ept]
}

fn attn_split(n: i64) -> i64 {
    if n <= 2 { 4 } else { 1 }
}

// -- block_prefetch.zig -----------------------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SourceKind {
    Weight,
    Words,
    Expert,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct L2Src {
    pub kind: SourceKind,
    pub name: String,
    pub index: u32,
    pub bytes: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum L2Site {
    O,
    F,
    X,
}

impl<'a> Emitter<'a> {
    pub(crate) fn lin_srcs(
        &self,
        out: &mut Vec<L2Src>,
        ws: &[String],
        ks: &[i64],
        ns: &[i64],
    ) -> Result<(), WindowError> {
        for ((w, &k), &n) in ws.iter().zip(ks).zip(ns) {
            if self.w.plain(w) {
                out.push(L2Src {
                    kind: SourceKind::Weight,
                    name: format!("{w}.plain"),
                    index: 0,
                    bytes: (4 * k * n) as u64,
                });
            } else {
                out.push(L2Src {
                    kind: SourceKind::Weight,
                    name: format!("{w}.suh"),
                    index: 0,
                    bytes: (2 * k) as u64,
                });
                out.push(L2Src {
                    kind: SourceKind::Weight,
                    name: format!("{w}.svh"),
                    index: 0,
                    bytes: (2 * n) as u64,
                });
            }
        }
        for ((w, &k), &n) in ws.iter().zip(ks).zip(ns) {
            if !self.w.plain(w) {
                out.push(L2Src {
                    kind: SourceKind::Words,
                    name: w.clone(),
                    index: 0,
                    bytes: self.trellis_bytes(w, k, n)?,
                });
            }
        }
        Ok(())
    }

    pub(crate) fn l2pf_sources(&self, layer: u32, site: L2Site) -> Result<Vec<L2Src>, WindowError> {
        let mut out = Vec::new();
        match site {
            L2Site::O => {
                let d = i64::from(self.cfg.hidden);
                let g = i64::from(self.rank_groups()?);
                let ki = (i64::from(self.cfg.heads) * i64::from(self.cfg.head_dim))
                    / i64::from(self.cfg.o_groups);
                let ws: Vec<String> = (0..g).map(|i| format!("L{layer}.attn.wo_a.{i}")).collect();
                let ks = vec![ki; g as usize];
                let ns = vec![i64::from(self.cfg.o_lora); g as usize];
                self.lin_srcs(&mut out, &ws, &ks, &ns)?;
                let wb = vec![format!("L{layer}.attn.wo_b")];
                self.lin_srcs(&mut out, &wb, &[g * i64::from(self.cfg.o_lora)], &[d])?;
            }
            L2Site::F => {
                let d = i64::from(self.cfg.hidden);
                let i = partition::share(
                    self.cfg.expert_width,
                    self.o.rank as usize,
                    self.o.world as usize,
                )
                .map_err(|_| WindowError::InvalidBlock)?
                .len as i64;
                let (ex_count, _) = self.cfg.experts_of(layer);
                let sh = format!("L{layer}.moe.shared.0.w1");
                let k2 = u64::from(self.w.k2(&sh).map_err(|e| self.fail(e))?);
                let shared = ((d / 16) as u64 * (i / 16) as u64) * 8 * k2 * 2;
                out.push(L2Src {
                    kind: SourceKind::Weight,
                    name: format!("L{layer}.moe.gate"),
                    index: 0,
                    bytes: u64::from(ex_count) * d as u64 * 2,
                });
                out.push(L2Src {
                    kind: SourceKind::Expert,
                    name: format!("s.L{layer}.ex.tp_g"),
                    index: ex_count,
                    bytes: shared,
                });
                out.push(L2Src {
                    kind: SourceKind::Expert,
                    name: format!("s.L{layer}.ex.tp_u"),
                    index: ex_count,
                    bytes: shared,
                });
            }
            L2Site::X => {
                let (xw, xk, xn) = self.x_group(layer)?;
                self.lin_srcs(&mut out, &xw, &xk, &xn)?;
                let (qw, qk, qn) = self.q_group(layer)?;
                self.lin_srcs(&mut out, &qw, &qk, &qn)?;
            }
        }
        Ok(out)
    }

    pub(crate) fn src_sizes(srcs: &[L2Src]) -> Vec<u64> {
        srcs.iter().map(|x| x.bytes).collect()
    }

    pub(crate) fn take(sizes: &[u64], l2pf_budget: u64) -> i64 {
        let mut left = l2pf_budget;
        let mut rows = 0i64;
        for &s in sizes {
            if left < 16 {
                break;
            }
            let n = left.min(s) / 16 * 16;
            if n == 0 {
                continue;
            }
            rows += 1;
            left -= n;
        }
        rows
    }

    pub(crate) fn prefetch_o(&mut self, layer: u32) -> Result<(), WindowError> {
        let sizes = Self::src_sizes(&self.l2pf_sources(layer, L2Site::O)?);
        let mut total: u64 = 0;
        let mut left = self.o.l2pf_budget;
        for &s in &sizes {
            if left < 16 {
                break;
            }
            let n = left.min(s) / 16 * 16;
            total += n;
            left -= n;
        }
        let chunk = self.o.l2pf_chunk;
        let pieces = if chunk <= 0 {
            1
        } else {
            total.div_ceil(chunk as u64)
        };
        let grid_pieces = pieces.div_ceil(128) as i64;
        let grid = 1.max(self.o.sms.min(grid_pieces));
        let rows = Self::take(&sizes, self.o.l2pf_budget);
        let table = self.buf(format!("s.L{layer}.pf.o"), Dt::I64, &[rows, 2])?;
        let opaque = OArg::OpaqueTable(table.tensor().ok_or(WindowError::Unsupported)?.clone());
        self.ext(
            "tf_dsv41_l2pf_v1.segments",
            vec![
                opaque,
                OArg::I(grid),
                OArg::I(128),
                OArg::I(chunk),
                OArg::B(true),
            ],
        )
    }

    pub(crate) fn paced(&mut self, role: String, rows: i64) -> Result<(), WindowError> {
        let ns = 1.max((self.o.l2pf_chunk as f64 / self.o.l2pf_pace_gbps).round() as i64);
        let table = self.buf(role, Dt::I64, &[rows, 2])?;
        let opaque = OArg::OpaqueTable(table.tensor().ok_or(WindowError::Unsupported)?.clone());
        self.ext(
            "tf_dsv41_l2pace_v1.paced",
            vec![
                opaque,
                OArg::I(self.o.l2pf_pace_ctas),
                OArg::I(self.o.l2pf_chunk),
                OArg::I(ns),
                OArg::I(0),
            ],
        )
    }

    pub(crate) fn prefetch_f(&mut self, layer: u32) -> Result<(), WindowError> {
        let srcs = self.l2pf_sources(layer, L2Site::F)?;
        let rows = Self::take(&Self::src_sizes(&srcs), self.o.l2pf_budget);
        self.paced(format!("s.L{layer}.pf.f"), rows)
    }

    pub(crate) fn prefetch_x(&mut self, nxt: u32) -> Result<(), WindowError> {
        let srcs = self.l2pf_sources(nxt, L2Site::X)?;
        let rows = Self::take(&Self::src_sizes(&srcs), self.o.l2pf_budget);
        self.paced(format!("s.L{nxt}.pf.x"), rows)
    }

    // -- block_moe.zig / block_wide.zig ------------------------------------------------------------------------

    pub(crate) fn coefs(&self, set: u8) -> Result<[OArg; 3], WindowError> {
        Ok([
            self.buf(format!("w.c{set}.pre"), Dt::F32, &[self.n, 4])?,
            self.buf(format!("w.c{set}.post"), Dt::F32, &[self.n, 4])?,
            self.buf(format!("w.c{set}.comb"), Dt::F32, &[self.n, 16])?,
        ])
    }

    pub(crate) fn await_coefs(&mut self) {
        if !self.df_pending {
            return;
        }
        self.df_pending = false;
        self.df_join = true;
    }

    pub(crate) fn mhc(
        &mut self,
        layer: Option<u32>,
        which: &str,
        mode: Mode,
    ) -> Result<(), WindowError> {
        self.mhc_into(layer, which, mode, false)
    }

    pub(crate) fn mhc_into(
        &mut self,
        layer: Option<u32>,
        which: &str,
        mode: Mode,
        in_place: bool,
    ) -> Result<(), WindowError> {
        if self.n > CUDA_ROWS || pf_on(self.n, mode, self.o.mhc_pf_rows) {
            let mut tap: Option<OArg> = None;
            if self.o.taps && mode == Mode::Boundary && which == "hc_attn" {
                if let Some(l) = layer {
                    let targets = self.cfg.dspark_targets.items();
                    if let Some(j) = targets.iter().position(|&x| x == l) {
                        let d = i64::from(self.cfg.hidden);
                        let w = targets.len() as i64 * d;
                        tap = Some(self.view(
                            ORole::Buf("w.taps".to_owned()),
                            Dt::Bf16,
                            &[self.n, d],
                            &[w, 1],
                            j as i64 * d * 2,
                        )?);
                    }
                }
            }
            return self.wide_mhc(layer, which, mode, in_place, tap);
        }
        let n = self.n;
        let d = i64::from(self.cfg.hidden);
        let post = mode == Mode::Boundary || mode == Mode::Final;
        let mix = mode != Mode::Final;
        let f0 = self.empty(Dt::F32)?;
        let b0 = self.empty(Dt::Bf16)?;
        let x = self.streams()?;
        let prev = self.coefs(self.coef)?;
        let next = self.coefs(1 - self.coef)?;
        let hm = i64::from(self.cfg.hc_mult);
        let (hc, nw) = if let Some(l) = layer {
            let hc = [
                self.buf(format!("s.L{l}.{which}.fn16"), Dt::Bf16, &[6 * hm, 4 * d])?,
                self.weight(format!("L{l}.{which}.base"), Dt::F32, &[6 * hm])?,
                self.weight(format!("L{l}.{which}.scale"), Dt::F32, &[3])?,
            ];
            let norm = if which == "hc_attn" {
                "attn_norm"
            } else {
                "ffn_norm"
            };
            let nw = self.weight(format!("L{l}.{norm}"), Dt::F32, &[d])?;
            (hc, nw)
        } else {
            (
                [b0.clone(), f0.clone(), f0.clone()],
                self.weight("norm".to_owned(), Dt::F32, &[d])?,
            )
        };
        let mut tap = b0.clone();
        if self.o.taps && mode == Mode::Boundary && which == "hc_attn" {
            if let Some(l) = layer {
                let targets = self.cfg.dspark_targets.items();
                if let Some(j) = targets.iter().position(|&x| x == l) {
                    let w = targets.len() as i64 * d;
                    tap = self.view(
                        ORole::Buf("w.taps".to_owned()),
                        Dt::Bf16,
                        &[n, d],
                        &[w, 1],
                        j as i64 * d * 2,
                    )?;
                }
            }
        }
        let xout = match mode {
            Mode::Site1 | Mode::Site2 => b0.clone(),
            Mode::Final => x.clone(),
            Mode::Boundary => {
                if in_place {
                    x.clone()
                } else {
                    self.spare()?
                }
            }
        };
        self.await_coefs();
        let world = i64::from(self.o.world);
        let g = if post {
            self.buf(
                format!("w.recv.{}", if which == "hc_ffn" { "attn" } else { "moe" }),
                Dt::Bf16,
                &[world, n, d],
            )?
        } else {
            b0.clone()
        };
        let pre_post = if post { prev[1].clone() } else { f0.clone() };
        let pre_comb = if post { prev[2].clone() } else { f0.clone() };
        let pre_pre = if post || mode == Mode::Site2 {
            prev[0].clone()
        } else {
            f0.clone()
        };
        let part = self.buf("L.mhc.part".to_owned(), Dt::F32, &[n, 4, 40, 32])?;
        let c = self.buf("L.mhc.c".to_owned(), Dt::Bf16, &[n, d])?;
        let out = self.buf("w.out".to_owned(), Dt::Bf16, &[n, d])?;
        let n0 = if mix { next[0].clone() } else { f0.clone() };
        let n1 = if mix { next[1].clone() } else { f0.clone() };
        let n2 = if mix { next[2].clone() } else { f0.clone() };
        let cnt = self.buf("w.mhc.cnt".to_owned(), Dt::I32, &[4])?;
        let eps = crate::block::dec(self.cfg.eps);
        let hc_eps = crate::block::dec(self.cfg.hc_eps);
        let alpha = crate::block::dec(self.cfg.hc_post_alpha);
        self.ext(
            "tf_dsv41_mhc_cuda_v1.run",
            vec![
                x.clone(),
                xout,
                g,
                pre_post,
                pre_comb,
                pre_pre,
                hc[0].clone(),
                hc[1].clone(),
                hc[2].clone(),
                part.clone(),
                c,
                tap,
                nw,
                out,
                n0,
                n1,
                n2,
                cnt,
                OArg::I(n),
                OArg::I(mode.backing()),
                OArg::F(eps),
                OArg::F(hc_eps),
                OArg::F(alpha),
                OArg::I(i64::from(self.cfg.hc_sinkhorn_iters)),
            ],
        )?;
        if self.o.r1 {
            self.append_last(vec![OArg::I(self.o.mhc_spin), OArg::I(i64::from(mix))])?;
            if mix && self.o.mhc_defer {
                self.df_side = true;
                self.df_pending = true;
            }
            if mix {
                let eps = crate::block::dec(self.cfg.eps);
                let hc_eps = crate::block::dec(self.cfg.hc_eps);
                let alpha = crate::block::dec(self.cfg.hc_post_alpha);
                self.ext(
                    "tf_dsv41_mhc_cuda_v1.coef",
                    vec![
                        part,
                        hc[1].clone(),
                        hc[2].clone(),
                        next[0].clone(),
                        next[1].clone(),
                        next[2].clone(),
                        OArg::I(n),
                        OArg::F(eps),
                        OArg::F(hc_eps),
                        OArg::F(alpha),
                        OArg::I(i64::from(self.cfg.hc_sinkhorn_iters)),
                    ],
                )?;
            }
        } else if self.o.r1_sig {
            self.append_last(vec![OArg::I(-1), OArg::I(0)])?;
        }
        if mix {
            self.coef = 1 - self.coef;
        }
        if mode == Mode::Boundary && !in_place {
            self.cur = 1 - self.cur;
        }
        Ok(())
    }

    pub(crate) fn norm_of(
        &self,
        layer: Option<u32>,
        which: &str,
        norm: Option<&str>,
    ) -> Result<OArg, WindowError> {
        let d = i64::from(self.cfg.hidden);
        if let Some(l) = layer {
            let name = if which == "hc_attn" {
                "attn_norm"
            } else {
                "ffn_norm"
            };
            self.weight(format!("L{l}.{name}"), Dt::F32, &[d])
        } else {
            self.weight((norm.unwrap_or("norm")).to_owned(), Dt::F32, &[d])
        }
    }

    pub(crate) fn finish_k(
        &mut self,
        coef: Option<(u32, &str, [OArg; 3])>,
        part: &OArg,
        c: &OArg,
        nw: &OArg,
    ) -> Result<(), WindowError> {
        let n = self.n;
        let d = i64::from(self.cfg.hidden);
        let hm = i64::from(self.cfg.hc_mult);
        let mix = coef.is_some();
        let base = if let Some((l, which, _)) = &coef {
            self.weight(format!("L{l}.{which}.base"), Dt::F32, &[6 * hm])?
        } else {
            part.clone()
        };
        let scale = if let Some((l, which, _)) = &coef {
            self.weight(format!("L{l}.{which}.scale"), Dt::F32, &[3])?
        } else {
            part.clone()
        };
        let (pre, post, comb) = if let Some((_, _, k)) = &coef {
            (k[0].clone(), k[1].clone(), k[2].clone())
        } else {
            (part.clone(), part.clone(), part.clone())
        };
        let out = self.buf("w.out".to_owned(), Dt::Bf16, &[n, d])?;
        let eps = crate::block::dec(self.cfg.eps);
        let hc_eps = crate::block::dec(self.cfg.hc_eps);
        let alpha = crate::block::dec(self.cfg.hc_post_alpha);
        let block = gcd(1024, d);
        self.triton(
            "_finish_k",
            [n, 1, 1],
            vec![
                ("PART", part.clone()),
                ("BASE", base),
                ("SCALE", scale),
                ("PRE", pre),
                ("POST", post),
                ("COMB", comb),
                ("C", c.clone()),
                ("NW", nw.clone()),
                ("OUT", out),
                ("eps", OArg::F(eps)),
                ("hc_eps", OArg::F(hc_eps)),
                ("post_alpha", OArg::F(alpha)),
                ("D", OArg::I(d)),
                ("NB", OArg::I(40)),
                ("ITERS", OArg::I(i64::from(self.cfg.hc_sinkhorn_iters))),
                ("COEF", OArg::B(mix)),
                ("BLOCK", OArg::I(block)),
                ("UNROLL", OArg::B(true)),
                ("NORM_FIRST", OArg::B(true)),
            ],
        )
    }

    pub(crate) fn wide_mhc(
        &mut self,
        layer: Option<u32>,
        which: &str,
        mode: Mode,
        in_place: bool,
        tap: Option<OArg>,
    ) -> Result<(), WindowError> {
        self.wide_mhc_norm(layer, which, mode, in_place, tap, None)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn wide_mhc_norm(
        &mut self,
        layer: Option<u32>,
        which: &str,
        mode: Mode,
        in_place: bool,
        tap: Option<OArg>,
        norm: Option<&str>,
    ) -> Result<(), WindowError> {
        let n = self.n;
        let pf = pf_on(n, mode, self.o.mhc_pf_rows);
        if (n <= CUDA_ROWS && !pf) || n > MAX_ROWS {
            return Err(WindowError::InvalidBlock);
        }
        self.await_coefs();
        let d = i64::from(self.cfg.hidden);
        let hm = i64::from(self.cfg.hc_mult);
        let post = mode == Mode::Boundary || mode == Mode::Final;
        let mix = mode != Mode::Final;
        let x = self.streams()?;
        let prev = self.coefs(self.coef)?;
        let next = self.coefs(1 - self.coef)?;
        let part = self.buf("L.mhc.part".to_owned(), Dt::F32, &[n, 4, 40, 32])?;
        let c = self.buf("L.mhc.c".to_owned(), Dt::Bf16, &[n, d])?;
        let spare = mode == Mode::Boundary && !in_place && n <= SPLIT_ROWS;
        let xout = if spare { self.spare()? } else { x.clone() };
        let world = i64::from(self.o.world);
        let g = if post {
            Some(self.buf(
                format!("w.recv.{}", if which == "hc_ffn" { "attn" } else { "moe" }),
                Dt::Bf16,
                &[world, n, d],
            )?)
        } else {
            None
        };
        let collapse = if mode == Mode::Site1 { 1 } else { 2 };
        let pre = if collapse == 2 {
            Some(prev[0].clone())
        } else {
            None
        };
        let fnw = if mix {
            let l = layer.ok_or(WindowError::InvalidBlock)?;
            Some(self.buf(format!("s.L{l}.{which}.fn16"), Dt::Bf16, &[6 * hm, hm * d])?)
        } else {
            None
        };
        if pf {
            let l = layer.ok_or(WindowError::InvalidBlock)?;
            let empty_bf16 = self.empty(Dt::Bf16)?;
            let empty_f32 = self.empty(Dt::F32)?;
            let gx = g.clone().unwrap_or_else(|| empty_bf16.clone());
            let postw = if post {
                prev[1].clone()
            } else {
                empty_f32.clone()
            };
            let combw = if post {
                prev[2].clone()
            } else {
                empty_f32.clone()
            };
            let prew = pre.clone().unwrap_or_else(|| empty_f32.clone());
            let fnarg = fnw.clone().ok_or(WindowError::InvalidBlock)?;
            let taparg = tap.clone().unwrap_or_else(|| empty_bf16.clone());
            let xo = if post {
                xout.clone()
            } else {
                empty_bf16.clone()
            };
            self.ext(
                "tf_dsv41_mhc_pf_v1.run",
                vec![
                    x.clone(),
                    xo,
                    gx,
                    postw,
                    combw,
                    prew,
                    fnarg,
                    part.clone(),
                    c.clone(),
                    taparg,
                    OArg::I(n),
                    OArg::I(mode.backing()),
                ],
            )?;
            let nw = self.norm_of(layer, which, norm)?;
            self.finish_k(None, &part, &c, &nw)?;
            if self.o.mhc_defer {
                self.df_side = true;
                self.df_pending = true;
            }
            let eps = crate::block::dec(self.cfg.eps);
            let hc_eps = crate::block::dec(self.cfg.hc_eps);
            let alpha = crate::block::dec(self.cfg.hc_post_alpha);
            self.ext(
                "tf_dsv41_mhc_cuda_v1.coef",
                vec![
                    part,
                    self.weight(format!("L{l}.{which}.base"), Dt::F32, &[6 * hm])?,
                    self.weight(format!("L{l}.{which}.scale"), Dt::F32, &[3])?,
                    next[0].clone(),
                    next[1].clone(),
                    next[2].clone(),
                    OArg::I(n),
                    OArg::F(eps),
                    OArg::F(hc_eps),
                    OArg::F(alpha),
                    OArg::I(i64::from(self.cfg.hc_sinkhorn_iters)),
                ],
            )?;
            self.coef = 1 - self.coef;
            if spare {
                self.cur = 1 - self.cur;
            }
            return Ok(());
        }
        let split = mix && n <= SPLIT_ROWS && !(post && !spare);
        let g_arg = g.clone().unwrap_or_else(|| x.clone());
        let post_arg = if post { prev[1].clone() } else { x.clone() };
        let comb_arg = if post { prev[2].clone() } else { x.clone() };
        let pre_arg = pre.clone().unwrap_or_else(|| x.clone());
        let fn_arg = fnw.clone().unwrap_or_else(|| x.clone());
        let tap_arg = tap.clone().unwrap_or_else(|| x.clone());
        let tap_stride = match &tap {
            Some(t) => self.stride0(t)?,
            None => 0,
        };
        let xout_arg = if post { xout.clone() } else { x.clone() };
        let g_rank = if post { n * d } else { 0 };
        self.triton(
            "_site",
            [cdiv(n, 16), 40, if split { 4 } else { 1 }],
            vec![
                ("X", x.clone()),
                ("x_stride", OArg::I(hm * d)),
                ("XOUT", xout_arg),
                ("G", g_arg),
                ("g_rank", OArg::I(g_rank)),
                ("POST", post_arg),
                ("COMB", comb_arg),
                ("PRE", pre_arg),
                ("FN", fn_arg),
                ("PART", part.clone()),
                ("C", c.clone()),
                ("TAP", tap_arg),
                ("tap_stride", OArg::I(tap_stride)),
                ("R", OArg::I(n)),
                ("D", OArg::I(d)),
                ("NB", OArg::I(40)),
                ("BM", OArg::I(16)),
                ("BK", OArg::I(16)),
                ("WORLD", OArg::I(if post { world } else { 1 })),
                ("POST_ON", OArg::B(post)),
                ("COLLAPSE", OArg::I(collapse)),
                ("MIX", OArg::B(mix)),
                ("TAP_ON", OArg::B(tap.is_some())),
                ("SPLIT", OArg::B(split)),
            ],
        )?;
        let nw = self.norm_of(layer, which, norm)?;
        let coef = if mix {
            Some((layer.ok_or(WindowError::InvalidBlock)?, which, next.clone()))
        } else {
            None
        };
        self.finish_k(coef, &part, &c, &nw)?;
        if mix {
            self.coef = 1 - self.coef;
        }
        if spare {
            self.cur = 1 - self.cur;
        }
        Ok(())
    }
}

fn gcd(a: i64, b: i64) -> i64 {
    let (mut x, mut y) = (a.abs(), b.abs());
    while y != 0 {
        let t = x % y;
        x = y;
        y = t;
    }
    x
}

impl<'a> Emitter<'a> {
    pub(crate) fn post_only(&mut self, out: Option<&OArg>) -> Result<(), WindowError> {
        let n = self.n;
        let d = i64::from(self.cfg.hidden);
        let x = self.streams()?;
        let xout = out.cloned().unwrap_or_else(|| x.clone());
        let prev = self.coefs(self.coef)?;
        self.await_coefs();
        let world = i64::from(self.o.world);
        let g = self.buf("w.recv.moe".to_owned(), Dt::Bf16, &[world, n, d])?;
        self.triton(
            "_site",
            [cdiv(n, 16), 40, 1],
            vec![
                ("X", x.clone()),
                ("x_stride", OArg::I(4 * d)),
                ("XOUT", xout),
                ("G", g),
                ("g_rank", OArg::I(n * d)),
                ("POST", prev[1].clone()),
                ("COMB", prev[2].clone()),
                ("PRE", x.clone()),
                ("FN", x.clone()),
                ("PART", x.clone()),
                ("C", x.clone()),
                ("TAP", x.clone()),
                ("tap_stride", OArg::I(0)),
                ("R", OArg::I(n)),
                ("D", OArg::I(d)),
                ("NB", OArg::I(40)),
                ("BM", OArg::I(16)),
                ("BK", OArg::I(16)),
                ("WORLD", OArg::I(world)),
                ("POST_ON", OArg::B(true)),
                ("COLLAPSE", OArg::I(0)),
                ("MIX", OArg::B(false)),
                ("TAP_ON", OArg::B(false)),
                ("SPLIT", OArg::B(false)),
            ],
        )
    }

    pub(crate) fn moe(&mut self, layer: u32) -> Result<(), WindowError> {
        let n = self.n;
        let d = i64::from(self.cfg.hidden);
        let backbone = self.cfg.is_backbone(layer);
        let fold = !backbone || self.o.expert_topp.is_none() || self.o.r1;
        let (ex_count, ex_topk) = self.cfg.experts_of(layer);
        let slots = i64::from(ex_topk) + 1;
        let et = i64::from(ex_count) + 1;
        let i_width = partition::share(
            self.cfg.expert_width,
            self.o.rank as usize,
            self.o.world as usize,
        )
        .map_err(|_| WindowError::InvalidBlock)?
        .len as i64;
        let p = n * slots;
        let rows = if backbone {
            self.o.expert_rows
        } else {
            self.o.dspark_rows
        };
        let sc = if backbone { "s.ex" } else { "s.dx" };
        let x = self.buf("w.out".to_owned(), Dt::Bf16, &[n, d])?;
        let pick = self.buf("L.pick".to_owned(), Dt::I32, &[n, slots])?;
        let wts = self.buf("L.wts".to_owned(), Dt::F32, &[n, slots])?;
        let uids = self.buf(format!("{sc}.ids"), Dt::I32, &[p])?;
        let ucount = self.buf(format!("{sc}.count"), Dt::I32, &[1])?;
        let members = self.buf(format!("{sc}.members"), Dt::I32, &[p, n])?;
        let rc = router_cfg(n);
        let grouped = fold && rc[2] == 0 && et <= 512;
        let scale = crate::block::dec(self.cfg.routed_scale);
        let empty_i32 = self.empty(Dt::I32)?;
        let (ug, uc, mem, et_arg) = if grouped {
            (uids.clone(), ucount.clone(), members.clone(), et)
        } else {
            (
                empty_i32.clone(),
                empty_i32.clone(),
                self.tensor(ORole::Empty, Dt::I32, &[0, 1])?,
                0,
            )
        };
        self.ext(
            "tf_dsv41_router_gemv_v2.route",
            vec![
                x.clone(),
                self.weight(
                    format!("L{layer}.moe.gate"),
                    Dt::Bf16,
                    &[i64::from(ex_count), d],
                )?,
                self.weight(
                    format!("L{layer}.moe.bias"),
                    Dt::F32,
                    &[i64::from(ex_count)],
                )?,
                pick.clone(),
                wts.clone(),
                self.buf("L.logits".to_owned(), Dt::F32, &[n, i64::from(ex_count)])?,
                self.buf("s.router.cnt".to_owned(), Dt::I32, &[128])?,
                OArg::I(i64::from(ex_topk)),
                OArg::I(slots),
                OArg::F(scale),
                OArg::I(rc[0]),
                OArg::I(rc[1]),
                OArg::I(rc[2]),
                OArg::B(true),
                OArg::B(fold),
                ug,
                uc,
                mem,
                OArg::I(et_arg),
                OArg::B(grouped),
            ],
        )?;
        if self.o.r1 {
            let pa = if backbone {
                if let Some(p) = self.o.expert_topp {
                    vec![
                        OArg::F(0.0),
                        OArg::F(p),
                        OArg::F(scale),
                        OArg::I(3),
                        OArg::I(0),
                        OArg::I(et),
                        OArg::I(0),
                    ]
                } else {
                    Vec::new()
                }
            } else {
                Vec::new()
            };
            self.append_last(vec![OArg::List(pa)])?;
        } else if self.o.r1_sig {
            self.append_last(vec![OArg::List(Vec::new())])?;
        }
        if !fold {
            self.triton(
                "_prune",
                [cdiv(n, 16), 1, 1],
                vec![
                    ("PICK", pick.clone()),
                    ("WTS", wts.clone()),
                    ("R", OArg::I(n)),
                    ("stride", OArg::I(slots)),
                    ("MIN_W", OArg::F(0.0)),
                    ("TOPP", OArg::F(self.o.expert_topp.unwrap_or(0.0))),
                    ("SCALE", OArg::F(scale)),
                    ("DROP", OArg::I(et)),
                    ("MIN_K", OArg::I(3)),
                    ("K", OArg::I(i64::from(ex_topk))),
                    ("KP", OArg::I(8)),
                    ("DUP", OArg::B(false)),
                    ("BR", OArg::I(16)),
                    ("ORIG", OArg::B(false)),
                ],
            )?;
            if self.o.r1_sig {
                self.append_last_named("KIT", OArg::B(false))?;
            }
            self.glue(
                "kit_weights",
                vec![
                    wts.clone(),
                    self.buf("L.wts16".to_owned(), Dt::F32, &[n, slots])?,
                ],
            )?;
        }
        let group_rot =
            !grouped && self.o.router_group_rot && n <= 64 && slots <= 9 && et <= 512 && d == 5120;
        if !grouped && !group_rot {
            self.ext(
                "tensorfold_exl3_experts_v1.group",
                vec![
                    pick.clone(),
                    uids.clone(),
                    ucount.clone(),
                    members.clone(),
                    OArg::I(n),
                    OArg::I(slots),
                    OArg::I(et),
                ],
            )?;
        }
        let pre = format!("s.L{layer}.ex");
        let xg = self.buf(format!("{sc}.xg"), Dt::F16, &[rows * slots, d])?;
        let xu = self.buf(format!("{sc}.xu"), Dt::F16, &[rows * slots, d])?;
        let xd = self.buf(format!("{sc}.xd"), Dt::F16, &[rows * slots, i_width])?;
        let z = self.buf(
            format!("{sc}.z"),
            Dt::F32,
            &[rows * slots * (4 * 2 * i_width).max(d)],
        )?;
        self.ext(
            if group_rot {
                "tensorfold_exl3_experts_v1.group_rot_in"
            } else {
                "tensorfold_exl3_experts_v1.rot_in"
            },
            vec![
                x.clone(),
                OArg::I(d),
                pick.clone(),
                self.buf(format!("{pre}.suh_g"), Dt::F16, &[et, d])?,
                self.buf(format!("{pre}.suh_u"), Dt::F16, &[et, d])?,
                xg.clone(),
                xu.clone(),
                OArg::I(n),
                OArg::I(d),
                OArg::I(slots),
                OArg::I(et),
            ],
        )?;
        if group_rot {
            self.append_last(vec![uids.clone(), ucount.clone(), members.clone()])?;
        }
        let r = self
            .w
            .experts
            .get(&layer)
            .copied()
            .ok_or(WindowError::NoWidth)?;
        let gu = crate::block::k2_range(r[0][0], r[0][1]).map_err(|e| self.fail(e))?;
        let dn = crate::block::k2_range(r[1][0], r[1][1]).map_err(|e| self.fail(e))?;
        let svh_g = self.buf(format!("{pre}.svh_g"), Dt::F16, &[et, i_width])?;
        let svh_u = self.buf(format!("{pre}.svh_u"), Dt::F16, &[et, i_width])?;
        let suh_d = self.buf(format!("{pre}.suh_d"), Dt::F16, &[et, i_width])?;
        let tp_g = self.buf(format!("{pre}.tp_g"), Dt::I64, &[et])?;
        let tp_u = self.buf(format!("{pre}.tp_u"), Dt::I64, &[et])?;
        let k2_g = self.buf(format!("{pre}.k2_g"), Dt::I32, &[et])?;
        let k2_u = self.buf(format!("{pre}.k2_u"), Dt::I32, &[et])?;
        let tp_d = self.buf(format!("{pre}.tp_d"), Dt::I64, &[et])?;
        let k2_d = self.buf(format!("{pre}.k2_d"), Dt::I32, &[et])?;
        let svh_d = self.buf(format!("{pre}.svh_d"), Dt::F16, &[et, d])?;
        let y = self.buf(format!("{sc}.y"), Dt::F32, &[rows * slots, d])?;
        let cw = if !fold {
            self.buf("L.wts16".to_owned(), Dt::F32, &[n, slots])?
        } else {
            wts.clone()
        };
        let out = self.buf(
            "L.moe".to_owned(),
            if self.o.r1 && backbone {
                Dt::Bf16
            } else {
                Dt::F32
            },
            &[n, d],
        )?;
        let limit = OArg::F(crate::block::dec(self.cfg.swiglu_limit));
        if self.o.x3ld_epi {
            let mt = cdiv(n, 16);
            let ticket = self.buf(
                format!("{sc}.epi"),
                Dt::I32,
                &[(p * mt * (i_width / 128)).max(n * (d / 128))],
            )?;
            self.ext(
                "tf_dsv41_x3ld_epi_v1.gateup",
                vec![
                    xg,
                    xu,
                    tp_g,
                    tp_u,
                    k2_g,
                    k2_u,
                    uids.clone(),
                    ucount.clone(),
                    members.clone(),
                    z.clone(),
                    OArg::I(2),
                    OArg::I(d),
                    OArg::I(i_width),
                    OArg::I(p),
                    OArg::I(4),
                    OArg::I(slots),
                    OArg::I(2),
                    OArg::I(8),
                    OArg::I(1),
                    OArg::I(gu[0]),
                    OArg::I(gu[1]),
                    pick.clone(),
                    svh_g,
                    svh_u,
                    suh_d,
                    xd.clone(),
                    OArg::I(et),
                    limit,
                    OArg::I(1),
                    ticket.clone(),
                ],
            )?;
            self.ext(
                "tf_dsv41_x3ld_epi_v1.down",
                vec![
                    xd.clone(),
                    xd,
                    tp_d.clone(),
                    tp_d,
                    k2_d.clone(),
                    k2_d,
                    uids.clone(),
                    ucount.clone(),
                    members.clone(),
                    z.clone(),
                    OArg::I(1),
                    OArg::I(i_width),
                    OArg::I(d),
                    OArg::I(p),
                    OArg::I(1),
                    OArg::I(slots),
                    OArg::I(2),
                    OArg::I(8),
                    OArg::I(1),
                    OArg::I(dn[0]),
                    OArg::I(dn[1]),
                    pick.clone(),
                    svh_d,
                    y,
                    cw,
                    out,
                    OArg::I(et),
                    ticket,
                ],
            )?;
            return Ok(());
        }
        self.ext(
            "tf_dsv41_x3ld_v1.grouped",
            vec![
                xg,
                xu,
                tp_g.clone(),
                tp_u.clone(),
                k2_g.clone(),
                k2_u.clone(),
                uids.clone(),
                ucount.clone(),
                members.clone(),
                z.clone(),
                OArg::I(2),
                OArg::I(d),
                OArg::I(i_width),
                OArg::I(p),
                OArg::I(4),
                OArg::I(slots),
                OArg::I(2),
                OArg::I(8),
                OArg::I(1),
                OArg::I(0),
                OArg::I(gu[0]),
                OArg::I(gu[1]),
                OArg::B(false),
            ],
        )?;
        self.ext(
            "tensorfold_exl3_experts_v1.gateup_epilogue",
            vec![
                z.clone(),
                pick.clone(),
                svh_g,
                svh_u,
                suh_d,
                xd.clone(),
                OArg::I(n),
                OArg::I(p),
                OArg::I(i_width),
                OArg::I(4),
                OArg::I(slots),
                OArg::I(et),
                limit,
                OArg::I(1),
            ],
        )?;
        self.ext(
            "tf_dsv41_x3ld_v1.grouped",
            vec![
                xd.clone(),
                xd,
                tp_d.clone(),
                tp_d,
                k2_d.clone(),
                k2_d,
                uids,
                ucount,
                members,
                z.clone(),
                OArg::I(1),
                OArg::I(i_width),
                OArg::I(d),
                OArg::I(p),
                OArg::I(1),
                OArg::I(slots),
                OArg::I(2),
                OArg::I(8),
                OArg::I(1),
                OArg::I(0),
                OArg::I(dn[0]),
                OArg::I(dn[1]),
                OArg::B(false),
            ],
        )?;
        self.ext(
            "tensorfold_exl3_experts_v1.down_combine",
            vec![
                z,
                pick,
                svh_d,
                y,
                cw,
                out,
                OArg::I(n),
                OArg::I(p),
                OArg::I(d),
                OArg::I(1),
                OArg::I(slots),
                OArg::I(et),
            ],
        )
    }

    pub(crate) fn engram(&mut self, layer: u32) -> Result<(), WindowError> {
        let n = self.n;
        let d = i64::from(self.cfg.hidden);
        let k = i64::from(self.cfg.hash_cols()) * i64::from(self.cfg.engram_head_dim);
        let nn = (i64::from(self.cfg.engram_max_ngram) + 1) * d;
        let kv = self.buf("L.engram.kv".to_owned(), Dt::Bf16, &[n, nn])?;
        self.glue(
            "engram_rows",
            vec![
                self.buf("L.engram.rows".to_owned(), Dt::Bf16, &[n, k])?,
                OArg::I(i64::from(layer)),
            ],
        )?;
        let rows = self.buf("L.engram.rows".to_owned(), Dt::Bf16, &[n, k])?;
        self.upstream(&format!("L{layer}.engram.wkv"), rows, k, nn, kv.clone())?;
        let qk = self.weight(
            format!("L{layer}.engram.qk"),
            Dt::F32,
            &[i64::from(self.cfg.hc_mult), d],
        )?;
        let streams = self.streams()?;
        let eps = crate::block::dec(self.cfg.eps);
        let clamp = crate::block::dec(self.cfg.engram_gate_clamp);
        let sqrt_d = (d as f64).sqrt();
        self.triton(
            "_fuse_dec",
            [n, 1, 1],
            vec![
                ("X", streams),
                ("x_stride", OArg::I(4 * d)),
                ("KV", kv),
                ("kv_stride", OArg::I(nn)),
                ("QK", qk.clone()),
                ("KEEP", qk.clone()),
                ("GATE", qk),
                ("eps", OArg::F(eps)),
                ("clamp", OArg::F(clamp)),
                ("sqrt_d", OArg::F(sqrt_d)),
                ("D", OArg::I(d)),
                ("BK", OArg::I(64)),
                ("UB", OArg::I(1024)),
                ("HAS_KEEP", OArg::B(false)),
                ("HAS_GATE", OArg::B(false)),
            ],
        )
    }

    pub(crate) fn finish(&mut self) -> Result<(), WindowError> {
        self.mhc(None, "", Mode::Final)?;
        let d = i64::from(self.cfg.hidden);
        let v = partition::share(self.cfg.vocab, self.o.rank as usize, self.o.world as usize)
            .map_err(|_| WindowError::InvalidBlock)?
            .len as i64;
        let logits = self.buf("w.logits".to_owned(), Dt::F32, &[self.n, v])?;
        let out = self.buf("w.out".to_owned(), Dt::Bf16, &[self.n, d])?;
        self.upstream("head", out, d, v, logits.clone())?;
        self.glue("kit_logits", vec![logits])
    }

    pub fn window(&mut self, layers: &[u32], head: bool) -> Result<(), WindowError> {
        let pos = self.pos()?;
        let pos64 = self.buf("w.pos64".to_owned(), Dt::I64, &[self.n])?;
        let lo = self.buf("w.lo".to_owned(), Dt::I32, &[self.n])?;
        self.glue("positions", vec![pos, pos64, lo])?;
        let streams = self.streams()?;
        let world = i64::from(self.o.world);
        let d = i64::from(self.cfg.hidden);
        let recv_moe = self.buf("w.recv.moe".to_owned(), Dt::Bf16, &[world, self.n, d])?;
        self.glue("embed", vec![streams, recv_moe])?;
        for (i, &layer) in layers.iter().enumerate() {
            if i > 0 {
                self.begin = Begin::Layer;
            }
            self.layer_ratio = self.cfg.compress_ratio(layer);
            if self.cfg.is_engram(layer) {
                if i > 0 {
                    self.post_only(None)?;
                }
                self.engram(layer)?;
                self.mhc(
                    Some(layer),
                    "hc_attn",
                    if i == 0 { Mode::Site1 } else { Mode::Site2 },
                )?;
            } else {
                self.mhc(
                    Some(layer),
                    "hc_attn",
                    if i == 0 { Mode::Site1 } else { Mode::Boundary },
                )?;
            }
            self.attention(layer)?;
            self.prefetch_f(layer)?;
            let part = self.buf("L.part".to_owned(), Dt::Bf16, &[self.n, d])?;
            let recv_attn = self.buf("w.recv.attn".to_owned(), Dt::Bf16, &[world, self.n, d])?;
            self.glue("exchange", vec![part, recv_attn])?;
            self.mhc(Some(layer), "hc_ffn", Mode::Boundary)?;
            self.moe(layer)?;
            if i + 1 < layers.len() {
                self.prefetch_x(layers[i + 1])?;
            }
            if self.o.r1 {
                let moe = self.buf("L.moe".to_owned(), Dt::Bf16, &[self.n, d])?;
                let recv_moe = self.buf("w.recv.moe".to_owned(), Dt::Bf16, &[world, self.n, d])?;
                self.glue("exchange", vec![moe, recv_moe])?;
            } else {
                let moe = self.buf("L.moe".to_owned(), Dt::F32, &[self.n, d])?;
                let recv_moe = self.buf("w.recv.moe".to_owned(), Dt::Bf16, &[world, self.n, d])?;
                self.glue("exchange_f32", vec![moe, recv_moe])?;
            }
            if self.o.trace {
                let y = self.buf("w.trace".to_owned(), Dt::Bf16, &[self.n, 4 * d])?;
                self.post_only(Some(&y))?;
                self.glue("trace", vec![y, OArg::I(i64::from(layer))])?;
            }
        }
        if head {
            self.finish()?;
        }
        Ok(())
    }
}

/// `block.emit`: the window's calls, or its refusal (`block.zig:531`).
///
/// # Errors
/// [`WindowError::Config`] when `cfg.validate()` refuses;
/// [`WindowError::InvalidBlock`] for the window bounds, output-group
/// partition or admission; `Unsupported`/`NoWidth` from the emitter helpers.
#[allow(clippy::too_many_arguments)]
pub fn emit(
    cfg: &Config,
    w: &crate::block::Widths,
    o: Options,
    layers: &[u32],
    n: i64,
    start: i64,
    head: bool,
) -> Result<Vec<OCall>, WindowError> {
    cfg.validate()?;
    if o.world == 0
        || o.world > 8
        || (o.world != 3 && (cfg.heads % o.world != 0 || cfg.o_groups % o.world != 0))
        || !(1..=64).contains(&n)
        || start < 0
        || o.limit < n
        || start > o.limit - n
        || o.rope_rows < n
        || start > o.rope_rows - n
    {
        return Err(WindowError::InvalidBlock);
    }
    partition::output_groups(cfg.o_groups, o.rank as usize, o.world as usize)
        .map_err(|_| WindowError::InvalidBlock)?;
    let ao = crate::block_admission::Options {
        world: o.world,
        rank: o.rank,
        expert_rows: o.expert_rows,
        dspark_rows: o.dspark_rows,
        branch_rows: o.branch_rows,
        prefill_rows: o.prefill_rows,
        image_rows: o.image_rows,
        expert_topp: o.expert_topp,
    };
    crate::block_admission::options(cfg, &ao, layers, n)?;
    let mut e = Emitter::new(cfg, w, o, n, start);
    e.window(layers, head)?;
    if o.holds_deferred(n) {
        hold_deferred_owned(&mut e.out);
    }
    Ok(e.out)
}

/// `block_calls.holdDeferred` over owned calls (`block_calls.zig:59`).
pub fn hold_deferred_owned(cs: &mut [OCall]) {
    let mut i: usize = 0;
    while i < cs.len() {
        let c = cs[i].clone();
        if !c.defer_side || c.defer_join || c.side || c.fork || c.join || c.begin != Begin::None {
            i += 1;
            continue;
        }
        let mut j = i + 1;
        while j < cs.len()
            && !cs[j].defer_join
            && !cs[j].defer_side
            && !(cs[j].glue && cs[j].name.starts_with("glue.exchange"))
        {
            j += 1;
        }
        if j == cs.len() || cs[j].defer_side {
            i += 1;
            continue;
        }
        for k in i + 1..j {
            cs[k - 1] = cs[k].clone();
        }
        cs[j - 1] = c;
        i = j;
    }
}

/// `branches.shared` over owned calls (`branches.zig:126`).
///
/// # Errors
/// The first structural mark/fork violation, in call order.
pub fn shared_owned(cs: &[OCall]) -> Result<Vec<String>, crate::branches::Error> {
    pub(crate) fn roles(
        arg: &OArg,
        mine: &mut std::collections::HashMap<String, u32>,
        val: u32,
        other: &std::collections::HashMap<String, u32>,
        out: &mut Vec<String>,
    ) {
        match arg {
            OArg::T(t) | OArg::OpaqueTable(t) => {
                if let ORole::Buf(b) = &t.role {
                    mine.insert(b.clone(), val);
                    if other.contains_key(b) && !out.iter().any(|x| x == b) {
                        out.push(b.clone());
                    }
                }
            }
            OArg::List(items) => {
                for y in items {
                    roles(y, mine, val, other, out);
                }
            }
            _ => {}
        }
    }
    let mut main_t: std::collections::HashMap<String, u32> = std::collections::HashMap::new();
    let mut side_t: std::collections::HashMap<String, u32> = std::collections::HashMap::new();
    let mut out: Vec<String> = Vec::new();
    let mut marks: [Option<u32>; crate::branches::MAX_MARKS] = [None; crate::branches::MAX_MARKS];
    let mut seq: u32 = 0;
    let mut open = false;
    for c in cs {
        if c.join {
            if !open {
                return Err(crate::branches::Error::JoinWithoutFork);
            }
            open = false;
            side_t.clear();
            marks = [None; crate::branches::MAX_MARKS];
        }
        if c.wait > 0 {
            let w = usize::from(c.wait);
            if !open || c.side || w > marks.len() {
                return Err(crate::branches::Error::WaitWithoutMark);
            }
            let at = marks[w - 1].ok_or(crate::branches::Error::WaitWithoutMark)?;
            side_t.retain(|_, v| *v > at);
        }
        if c.fork {
            open = true;
            main_t.clear();
        }
        if c.side && !open {
            return Err(crate::branches::Error::SideOutsideFork);
        }
        if c.side {
            seq += 1;
            for x in &c.args {
                roles(&x.arg, &mut side_t, seq, &main_t, &mut out);
            }
            if c.mark > 0 {
                let m = usize::from(c.mark);
                if m > marks.len() {
                    return Err(crate::branches::Error::WaitWithoutMark);
                }
                marks[m - 1] = Some(seq);
            }
        } else {
            for x in &c.args {
                roles(&x.arg, &mut main_t, 0, &side_t, &mut out);
            }
        }
    }
    if open {
        return Err(crate::branches::Error::OpenFork);
    }
    Ok(out)
}

fn cdiv(a: i64, b: i64) -> i64 {
    (a + b - 1).div_euclid(b)
}
