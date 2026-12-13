//! DeepSeek-V4.1 kernel shapes: attention, top-k, mHC, router and prefill GEMM
//! args, symbols and checks.
//!
//! Port of `zig/src/families/deepseek_v41/kernels_shapes.zig` (430 lines).

/// A shape that does not hold, or a combination the kernels do not have.
///
/// Upstream: `kernels_shapes.zig:5  pub const Error`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Shape,
    Unsupported,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::Shape => "shape",
            Error::Unsupported => "unsupported",
        })
    }
}

impl std::error::Error for Error {}

/// attn_cuda.cu: dsv41_attn
///
/// Upstream: `kernels_shapes.zig:9  pub const attn`.
pub mod attn {
    use super::Error;

    pub const NCH: usize = 5;
    pub const BMQ: i64 = 16;
    pub const WINDOW: i32 = 128;
    pub const NT: usize = 256;
    pub const SMEM: u32 = 98816;

    /// The launch arguments, a C layout.
    #[repr(C)]
    #[derive(Clone, Copy, Debug, Default, PartialEq)]
    pub struct Args {
        pub q: u64,
        pub cv: u64,
        pub csc: u64,
        pub cvs: i64,
        pub css: i64,
        pub tok: u64,
        pub ts: i64,
        pub cnt: u64,
        pub sv: u64,
        pub ssc: u64,
        pub svs: i64,
        pub sss: i64,
        pub lo: u64,
        pub hi: u64,
        pub pos: u64,
        pub sl: u64,
        pub pt: u64,
        pub pts: i64,
        pub psh: i32,
        pub sink: u64,
        pub cs: u64,
        pub csst: i64,
        pub po: u64,
        pub pm: u64,
        pub pl: u64,
        pub out: u64,
        pub ticket: u64,
        pub r: i32,
        pub h: i32,
        pub ring: i32,
        pub has_comp: i32,
        pub qrope: i32,
    }

    /// The mangled `attn_kernel` name.
    pub fn symbol(kw: u32, rows: bool, hi: bool) -> String {
        format!(
            "_ZN10dsv41_attn11attn_kernelILi{kw}ELb{}ELb{}EEEvNS_4ArgsE",
            u8::from(rows),
            u8::from(hi)
        )
    }

    /// R1 `split_kernel<KW, ROWS, HAS_HI, P>`: P CTAs a chunk, a cluster of P
    /// (P 4); the same bits as `attn_kernel`.
    pub fn split_symbol(kw: u32, rows: bool, hi: bool, p: u32) -> String {
        format!(
            "_ZN10dsv41_attn12split_kernelILi{kw}ELb{}ELb{}ELi{p}EEEvNS_4ArgsE",
            u8::from(rows),
            u8::from(hi)
        )
    }

    /// `attn_part_kernel<KW, ROWS, HAS_HI>`: `attn_kernel` with a partial last
    /// head tile (H not a multiple of 16).
    pub fn part_symbol(kw: u32, rows: bool, hi: bool) -> String {
        format!(
            "_ZN10dsv41_attn16attn_part_kernelILi{kw}ELb{}ELb{}EEEvNS_4ArgsE",
            u8::from(rows),
            u8::from(hi)
        )
    }

    /// `split_kernel<KW, ROWS, HAS_HI, P + 16>`: the split kernel with
    /// `attn_part_kernel`'s last partial tile.
    pub fn split_part_symbol(kw: u32, rows: bool, hi: bool, p: u32) -> String {
        split_symbol(kw, rows, hi, p + PART_TILE)
    }

    /// `split_kernel`'s P flag for a partial last head tile (attn_split.cuh
    /// PART_TILE).
    pub const PART_TILE: u32 = 16;

    /// The head tiles a (chunk, row): ceil(H / 16). A head count that is not a
    /// multiple of 16 runs the part kernels.
    pub fn tiles(h: i64) -> i64 {
        (h + BMQ - 1).div_euclid(BMQ)
    }

    /// The heads the scratch partials and the ticket are laid out over: whole
    /// tiles.
    pub fn scratch_heads(h: i64) -> i64 {
        tiles(h) * BMQ
    }

    /// `Split<P>::SMEM`: P 1 the same as `attn_kernel`'s, P 4 the S rows' B
    /// pairs beside the PV slice.
    pub fn split_smem(p: u32) -> u32 {
        if p == 4 { 100864 } else { SMEM }
    }

    /// The ticket's ranks a (row, head tile) once any launch splits: the
    /// ticket buffer must hold `R tiles(H) * MAXP`.
    pub const MAXP: u32 = 4;

    /// `attn_cuda.split(R)` (TF_DSV41_ATTN_SPLIT on): P 4 up to `split_rows`
    /// rows (2), P 1 above.
    pub fn split_for(rows: usize, split_rows: usize) -> u32 {
        if rows <= split_rows { 4 } else { 1 }
    }

    /// `dispatch()`: the instance index (kw 4 | rows | has_hi), after its
    /// checks; a partial last tile runs the twins.
    pub fn instance(a: Args, kw: u32, rows: bool, has_hi: bool) -> Result<usize, Error> {
        if a.r < 1 || a.h < 1 || a.ring < WINDOW || (a.ring & (a.ring - 1)) != 0 {
            return Err(Error::Shape);
        }
        Ok(usize::from(kw == 4) * 4 + usize::from(rows) * 2 + usize::from(has_hi))
    }
}

/// topk_cuda.cu: dsv41_topk
///
/// Upstream: `kernels_shapes.zig:108  pub const topk`.
pub mod topk {
    pub const NT: usize = 512;
    pub const MAXCL: usize = 8;
    pub const MAXEPT: usize = 31;

    /// One job, a C layout.
    #[repr(C)]
    #[derive(Clone, Copy, Debug, Default, PartialEq)]
    pub struct Job {
        pub s: u64,
        pub ss: i64,
        pub cand: u64,
        pub cs: i64,
        pub out: u64,
        pub os: i64,
        pub cnt: u64,
        pub nk: i32,
        pub k: i32,
        pub mode: i32,
        pub ept: i32,
    }

    /// The launch arguments, a C layout.
    #[repr(C)]
    #[derive(Clone, Copy, Debug, Default, PartialEq)]
    pub struct Args {
        pub job: [Job; 2],
        pub pos: u64,
        pub pos64: i32,
        pub ratio: i32,
        pub bs: i32,
    }

    pub const SYMBOL: &str = "_ZN10dsv41_topk11topk_kernelENS_4ArgsE";

    /// topk_b.cu (ours, TF_DSV41_INDEX_BOUND): `topk_kernel` with each row
    /// stopped at its own visible end, the same Args.
    pub const SYMBOL_B: &str = "_ZN10dsv41_topk13topk_b_kernelENS_4ArgsE";

    pub fn smem(ept: usize) -> u32 {
        (NT * ept * 4) as u32
    }
}

/// mhc_cuda.cu: dsv41_mhc (decode boundary, <= 16 rows)
///
/// Upstream: `kernels_shapes.zig:131  pub const mhc`.
pub mod mhc {
    use super::Error;

    pub const NB: usize = 40;
    pub const NT: usize = 128;
    pub const MAXR: i32 = 16;
    pub const ROWB: usize = 128;

    /// `coef_kernel` is a CTA a row: TF_DSV41_MHC_PFDEC launches it past
    /// MAXR, up to a decode window's 64 rows.
    pub const COEF_ROWS: usize = 64;

    /// The launch arguments, a C layout.
    #[repr(C)]
    #[derive(Clone, Copy, Debug, Default, PartialEq)]
    pub struct Args {
        pub x: u64,
        pub xs: i64,
        pub xout: u64,
        pub g: u64,
        pub gr: i64,
        pub world: i32,
        pub gbf16: i32,
        pub post: u64,
        pub comb: u64,
        pub pre: u64,
        pub fn_: u64,
        pub base: u64,
        pub scale: u64,
        pub part: u64,
        pub c: u64,
        pub tap: u64,
        pub ts: i64,
        pub nw: u64,
        pub nwbf16: i32,
        pub out: u64,
        pub opre: u64,
        pub opost: u64,
        pub ocomb: u64,
        pub cnt: u64,
        pub r: i32,
        pub eps: f32,
        pub hc_eps: f32,
        pub post_alpha: f32,
        pub iters: i32,
        pub spin: i64,
        pub defer: i32,
    }

    pub const COEF_SYMBOL: &str = "_ZN9dsv41_mhc11coef_kernelENS_4ArgsE";

    /// One instance's flags.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct Instance {
        pub post: bool,
        pub coll: u32,
        pub mix: bool,
        pub all4: bool,
        pub fn32: bool,
    }

    /// (POST, COLL, MIX, ALL4, FN32) of dispatch's cases, by `mode * 2 + fn32`
    /// (mode 3 ignores fn32).
    pub const INSTANCES: [Instance; 7] = [
        Instance {
            post: true,
            coll: 2,
            mix: true,
            all4: false,
            fn32: false,
        },
        Instance {
            post: true,
            coll: 2,
            mix: true,
            all4: false,
            fn32: true,
        },
        Instance {
            post: false,
            coll: 1,
            mix: true,
            all4: false,
            fn32: false,
        },
        Instance {
            post: false,
            coll: 1,
            mix: true,
            all4: false,
            fn32: true,
        },
        Instance {
            post: false,
            coll: 2,
            mix: true,
            all4: false,
            fn32: false,
        },
        Instance {
            post: false,
            coll: 2,
            mix: true,
            all4: false,
            fn32: true,
        },
        Instance {
            post: true,
            coll: 2,
            mix: false,
            all4: true,
            fn32: false,
        },
    ];

    /// `boundary_kernel<POST, COLL, MIX, ALL4, FN32, TAIL>` (TAIL: R1's
    /// parallel tail, default false: still mangled).
    pub fn symbol(i: usize, tail: bool) -> String {
        let s = INSTANCES[i];
        format!(
            "_ZN9dsv41_mhc15boundary_kernelILb{}ELi{}ELb{}ELb{}ELb{}ELb{}EEEvNS_4ArgsE",
            u8::from(s.post),
            s.coll,
            u8::from(s.mix),
            u8::from(s.all4),
            u8::from(s.fn32),
            u8::from(tail)
        )
    }

    /// `dispatch()`: mode 0 boundary, 1 site from stream 0, 2 site with a
    /// carried pre-mix, 3 final.
    pub fn instance(a: Args, mode: u32, fn32: bool) -> Result<usize, Error> {
        if a.r < 1 || a.r > MAXR || a.world < 1 || a.world > 8 {
            return Err(Error::Shape);
        }
        if mode == 3 {
            return Ok(6);
        }
        if mode > 2 {
            return Err(Error::Unsupported);
        }
        Ok((mode * 2 + u32::from(fn32)) as usize)
    }
}

/// mhc_pf.cu: dsv41_mhc_pf (prefill site, 16 rows a CTA)
///
/// Upstream: `kernels_shapes.zig:206  pub const mhc_pf`.
pub mod mhc_pf {
    use super::Error;

    pub const NB: usize = 40;
    pub const NT: usize = 128;
    pub const BM: usize = 16;
    pub const MAXW: i32 = 8;

    /// The launch arguments, a C layout.
    #[repr(C)]
    #[derive(Clone, Copy, Debug, Default, PartialEq)]
    pub struct Args {
        pub x: u64,
        pub xs: i64,
        pub xout: u64,
        pub g: u64,
        pub gr: i64,
        pub world: i32,
        pub gbf16: i32,
        pub post: u64,
        pub comb: u64,
        pub pre: u64,
        pub fn_: u64,
        pub part: u64,
        pub c: u64,
        pub tap: u64,
        pub ts: i64,
        pub r: i32,
    }

    /// `Lay<FN32>::BYTES`: staged streams, the collapsed rows and fn.
    pub fn smem(fn32: bool) -> u32 {
        let pb = 128 + 8;
        let pf = 128 + 4;
        let xs = 4 * BM * pb * 2;
        let cs = BM * pb * 2;
        let fnb: u32 = if fn32 {
            (4 * 24 * pf * 4) as u32
        } else {
            (4 * 24 * pb * 2) as u32
        };
        (xs + cs) as u32 + fnb
    }

    /// One instance's flags.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct Instance {
        pub case: u32,
        pub post: bool,
        pub coll: u32,
        pub fn32: bool,
        pub tap: bool,
    }

    /// (POST, COLL, FN32, TAP) by dispatch's case (`mode * 4 + fn32 * 2 +
    /// tap`).
    pub const INSTANCES: [Instance; 8] = [
        Instance {
            case: 0,
            post: true,
            coll: 2,
            fn32: false,
            tap: false,
        },
        Instance {
            case: 1,
            post: true,
            coll: 2,
            fn32: false,
            tap: true,
        },
        Instance {
            case: 2,
            post: true,
            coll: 2,
            fn32: true,
            tap: false,
        },
        Instance {
            case: 3,
            post: true,
            coll: 2,
            fn32: true,
            tap: true,
        },
        Instance {
            case: 4,
            post: false,
            coll: 1,
            fn32: false,
            tap: false,
        },
        Instance {
            case: 6,
            post: false,
            coll: 1,
            fn32: true,
            tap: false,
        },
        Instance {
            case: 8,
            post: false,
            coll: 2,
            fn32: false,
            tap: false,
        },
        Instance {
            case: 10,
            post: false,
            coll: 2,
            fn32: true,
            tap: false,
        },
    ];

    pub fn symbol(i: usize) -> String {
        let s = INSTANCES[i];
        format!(
            "_ZN12dsv41_mhc_pf11site_kernelILb{}ELi{}ELb{}ELb{}EEEvNS_4ArgsE",
            u8::from(s.post),
            s.coll,
            u8::from(s.fn32),
            u8::from(s.tap)
        )
    }

    pub fn instance(a: Args, mode: u32, fn32: bool, tap: bool) -> Result<usize, Error> {
        if a.r < 1 || a.world < 1 || a.world > MAXW || (tap && mode != 0) {
            return Err(Error::Shape);
        }
        let case = mode * 4 + u32::from(fn32) * 2 + u32::from(tap);
        for (i, s) in INSTANCES.iter().enumerate() {
            if s.case == case {
                return Ok(i);
            }
        }
        Err(Error::Unsupported)
    }
}

/// router_gemv.cu: dsv41_rg
///
/// Upstream: `kernels_shapes.zig:272  pub const rg`.
pub mod rg {
    use super::Error;

    pub const D: usize = 5120;
    pub const EPL: usize = 16;
    pub const KMAX: i32 = 8;
    pub const GE_MAX: i32 = 512;
    pub const RTS: [u32; 5] = [1, 2, 4, 8, 16];
    pub const WIDE: [[u32; 2]; 4] = [[8, 1], [4, 1], [8, 2], [4, 2]];
    pub const NARROW: [u32; 4] = [1, 2, 4, 8];

    /// The prune rule folded into the selection.
    #[repr(C)]
    #[derive(Clone, Copy, Debug, Default, PartialEq)]
    pub struct Prune {
        pub min_w: f32,
        pub topp: f32,
        pub scale: f32,
        pub min_k: i32,
        pub orig: i32,
        pub drop: i32,
        pub dup: i32,
        pub on: i32,
    }

    /// The launch arguments, a C layout.
    #[repr(C)]
    #[derive(Clone, Copy, Debug, Default, PartialEq)]
    pub struct Args {
        pub x: u64,
        pub xs: i64,
        pub w: u64,
        pub bias: u64,
        pub pick: u64,
        pub wts: u64,
        pub lg: u64,
        pub cnt: u64,
        pub r: i32,
        pub e: i32,
        pub k: i32,
        pub slots: i32,
        pub select: i32,
        pub scale: f32,
        pub kit: i32,
        pub gid: u64,
        pub gcnt: u64,
        pub gmem: u64,
        pub ge: i32,
        pub maxm: i32,
        pub group: i32,
        pub prune: Prune,
    }

    /// The binding's prune vector (7 doubles, empty: off) as the kernel's
    /// struct (fp32 thresholds, as it rounds them).
    pub fn prune_of(v: &[f64]) -> Result<Prune, Error> {
        if v.is_empty() {
            return Ok(Prune::default());
        }
        if v.len() != 7 {
            return Err(Error::Shape);
        }
        Ok(Prune {
            min_w: v[0] as f32,
            topp: v[1] as f32,
            scale: v[2] as f32,
            min_k: v[3] as i32,
            orig: v[4] as i32,
            drop: v[5] as i32,
            dup: v[6] as i32,
            on: 1,
        })
    }

    pub fn gemv_symbol(rt: u32, nw: u32, ew: u32) -> String {
        format!("_ZN8dsv41_rg11gemv_kernelILi{rt}ELi{nw}ELi{ew}EEEvNS_4ArgsE")
    }

    pub fn narrow_symbol(rt: u32, nw: u32) -> String {
        format!("_ZN8dsv41_rg13narrow_kernelILi{rt}ELi{nw}EEEvNS_4ArgsE")
    }

    /// `dsv41_rg_route_cuda`'s checks (row stride / alignment of x and the
    /// buffer sizes are the caller's).
    pub fn check(
        a: Args,
        rt: u32,
        nw: u32,
        ew: u32,
        lg_len: usize,
        cnt_len: usize,
    ) -> Result<(), Error> {
        let e = a.e as usize;
        let r = a.r as usize;
        if !(1..=32 * EPL).contains(&e)
            || !(1..=KMAX).contains(&a.k)
            || a.k > a.e
            || a.slots < a.k
            || a.slots > a.k + 1
        {
            return Err(Error::Shape);
        }
        if lg_len < r * e {
            return Err(Error::Shape);
        }
        if a.select != 0 && cnt_len < r.div_ceil(rt as usize) {
            return Err(Error::Shape);
        }
        let is_wide = (nw == 4 || nw == 8) && (ew == 1 || ew == 2);
        let is_narrow = ew == 0 && matches!(nw, 1 | 2 | 4 | 8);
        if !RTS.contains(&rt) || !(is_wide || is_narrow) {
            return Err(Error::Unsupported);
        }
        if a.group != 0
            && (a.select == 0 || !is_narrow || r > rt as usize || a.ge < 1 || a.ge > GE_MAX)
        {
            return Err(Error::Shape);
        }
        Ok(())
    }
}

/// pfdense.cuh: dsv41_pfd (fused prefill dense GEMM, one fatbin a width)
///
/// Upstream: `kernels_shapes.zig:345  pub const pfd`.
pub mod pfd {
    use super::Error;

    pub const K2S: [u32; 4] = [8, 10, 12, 16];

    /// DSV41_PFD_CFGS: (BM, WM, WN, KS, NST) by id.
    pub const CFGS: [[u32; 5]; 8] = [
        [128, 2, 4, 2, 3],
        [128, 2, 4, 2, 4],
        [128, 4, 2, 2, 3],
        [64, 2, 2, 2, 4],
        [64, 1, 4, 2, 4],
        [128, 2, 4, 2, 2],
        [32, 1, 4, 2, 4],
        [256, 4, 2, 2, 3],
    ];

    /// The output element type.
    #[repr(i32)]
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum OutType {
        F16 = 0,
        Bf16 = 1,
        F32 = 2,
    }

    /// The launch arguments, a C layout.
    #[repr(C)]
    #[derive(Clone, Copy, Debug, Default, PartialEq)]
    pub struct Args {
        pub xh: u64,
        pub t: u64,
        pub stride_k: i64,
        pub stride_nb: i64,
        pub svh: u64,
        pub bias: u64,
        pub out: u64,
        pub o_stride: i64,
        pub m: i32,
        pub k: i32,
        pub n: i32,
        pub group: i32,
        pub out_type: i32,
    }

    pub fn threads(cfg: usize) -> u32 {
        CFGS[cfg][1] * CFGS[cfg][2] * 32
    }

    /// `Lay<K2, LANES, Cfg>::SMEM` (the layout does not depend on LANES).
    pub fn smem(cfg: usize, k2: u32) -> u32 {
        let [bm, wm, _, ks, nst] = CFGS[cfg];
        let a_bytes = bm * (16 * ks) * 2;
        let w_bytes = ks * 8 * (4 * k2) * 4;
        let ring = nst * (a_bytes + w_bytes);
        let main = ring + 2 * (ks * 8 * 32 * 16);
        let epi = (bm / wm) * 128 * 2 * 2;
        main.max(epi)
    }

    pub fn symbol(k2: u32, lanes: bool, cfg: usize) -> String {
        let c = CFGS[cfg];
        format!(
            "_ZN9dsv41_pfd10pfd_kernelILi{k2}ELb{}ENS_3CfgILi{}ELi{}ELi{}ELi{}ELi{}EEEEEvNS_4ArgsE",
            u8::from(lanes),
            c[0],
            c[1],
            c[2],
            c[3],
            c[4]
        )
    }

    pub fn dequant_symbol(k2: u32, lanes: bool) -> String {
        format!(
            "_ZN9dsv41_pfd18pfd_dequant_kernelILi{k2}ELb{}EEEvPKjxxP6__halfi",
            u8::from(lanes)
        )
    }

    /// `pfdense.cpp gemm`'s checks on the shapes and strides (dtype /
    /// alignment are the caller's).
    pub fn check(a: Args, k2: u32, lanes: bool, cfg: usize, words: usize) -> Result<(), Error> {
        if !K2S.contains(&k2) || (lanes && k2 == 16) {
            return Err(Error::Unsupported);
        }
        if cfg >= CFGS.len() {
            return Err(Error::Unsupported);
        }
        let ks: i64 = i64::from(CFGS[cfg][3]);
        let k: i64 = i64::from(a.k);
        let n: i64 = i64::from(a.n);
        if a.m < 1 || k % 128 != 0 || k < 128 || k % (16 * ks) != 0 {
            return Err(Error::Shape);
        }
        if n % 128 != 0 || n < 128 || a.o_stride % 2 != 0 || a.o_stride < n {
            return Err(Error::Shape);
        }
        let tw: i64 = 4 * i64::from(k2);
        if a.stride_k % 4 != 0
            || a.stride_nb % 4 != 0
            || a.stride_k < 8 * tw
            || a.stride_nb < 8 * tw
        {
            return Err(Error::Shape);
        }
        let last = (k / 16 - 1) * a.stride_k + (n / 128 - 1) * a.stride_nb + 8 * tw;
        if last > words as i64 {
            return Err(Error::Shape);
        }
        if a.group < 1 || a.group > 1024 {
            return Err(Error::Shape);
        }
        Ok(())
    }

    /// `pfdense.heuristic` (no sweep table): the largest row tile whose last
    /// wave is not mostly empty.
    pub fn heuristic(k: usize, n: usize, k2: u32, m: usize, sms: usize) -> [usize; 2] {
        let nb = n / 128;
        let mut best: Option<usize> = None;
        let mut best_eff: f64 = -1.0;
        for cfg in [0usize, 3, 6] {
            if k % (16 * CFGS[cfg][3] as usize) != 0 {
                continue;
            }
            let bm = CFGS[cfg][0] as usize;
            let blocks: usize = if 2 * (smem(cfg, k2) as usize + 1024) <= 102400 {
                2
            } else {
                1
            };
            let ctas = m.div_ceil(bm) * nb;
            let slots = sms * blocks;
            let eff = ctas as f64 / (ctas.div_ceil(slots) * slots) as f64;
            if eff > best_eff + 0.10 {
                best = Some(cfg);
                best_eff = eff;
            }
        }
        [best.unwrap_or(0), 8]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{offset_of, size_of};

    /// Upstream's comptime layout assertions, as a walk.
    #[test]
    fn the_c_layouts_keep_their_offsets() {
        assert_eq!(offset_of!(attn::Args, psh), 144);
        assert_eq!(offset_of!(attn::Args, sink), 152);
        assert_eq!(offset_of!(attn::Args, qrope), 232);
        assert_eq!(size_of::<attn::Args>(), 240);
        assert_eq!(size_of::<topk::Job>(), 72);
        assert_eq!(offset_of!(topk::Args, pos), 144);
        assert_eq!(size_of::<topk::Args>(), 168);
        assert_eq!(offset_of!(mhc::Args, post), 48);
        assert_eq!(offset_of!(mhc::Args, nwbf16), 136);
        assert_eq!(offset_of!(mhc::Args, r), 184);
        assert_eq!(offset_of!(mhc::Args, spin), 208);
        assert_eq!(size_of::<mhc::Args>(), 224);
        assert_eq!(offset_of!(mhc_pf::Args, r), 112);
        assert_eq!(size_of::<mhc_pf::Args>(), 120);
        assert_eq!(size_of::<rg::Prune>(), 32);
        assert_eq!(offset_of!(rg::Args, gid), 96);
        assert_eq!(offset_of!(rg::Args, group), 128);
        assert_eq!(offset_of!(rg::Args, prune), 132);
        assert_eq!(size_of::<rg::Args>(), 168);
        assert_eq!(offset_of!(pfd::Args, m), 64);
        assert_eq!(size_of::<pfd::Args>(), 88);
    }

    /// Upstream has no walk for the helpers; this one pins the geometry.
    #[test]
    fn the_shape_helpers_agree() {
        assert_eq!(attn::tiles(16), 1);
        assert_eq!(attn::tiles(17), 2);
        assert_eq!(attn::scratch_heads(17), 32);
        assert_eq!(attn::split_smem(4), 100864);
        assert_eq!(attn::split_smem(1), attn::SMEM);
        assert_eq!(attn::split_for(2, 2), 4);
        assert_eq!(attn::split_for(3, 2), 1);
        assert_eq!(
            attn::symbol(4, true, false),
            "_ZN10dsv41_attn11attn_kernelILi4ELb1ELb0EEEvNS_4ArgsE"
        );
        assert_eq!(
            attn::split_part_symbol(4, false, true, 2),
            "_ZN10dsv41_attn12split_kernelILi4ELb0ELb1ELi18EEEvNS_4ArgsE"
        );

        let good = attn::Args {
            r: 1,
            h: 1,
            ring: 128,
            ..attn::Args::default()
        };
        assert_eq!(attn::instance(good, 4, true, true), Ok(7));
        assert_eq!(
            attn::instance(attn::Args { ring: 100, ..good }, 4, false, false),
            Err(Error::Shape)
        );

        assert_eq!(topk::smem(31), 512 * 31 * 4);

        assert_eq!(
            mhc::instance(
                mhc::Args {
                    r: 1,
                    world: 8,
                    ..Default::default()
                },
                3,
                true
            ),
            Ok(6)
        );
        assert_eq!(
            mhc::instance(
                mhc::Args {
                    r: 1,
                    world: 1,
                    ..Default::default()
                },
                1,
                true
            ),
            Ok(3)
        );
        assert_eq!(
            mhc::instance(
                mhc::Args {
                    r: 17,
                    world: 1,
                    ..Default::default()
                },
                0,
                false
            ),
            Err(Error::Shape)
        );
        assert_eq!(
            mhc::instance(
                mhc::Args {
                    r: 1,
                    world: 1,
                    ..Default::default()
                },
                7,
                false
            ),
            Err(Error::Unsupported)
        );

        assert_eq!(
            mhc_pf::instance(
                mhc_pf::Args {
                    r: 1,
                    world: 1,
                    ..Default::default()
                },
                0,
                false,
                true
            ),
            Ok(1)
        );
        assert_eq!(
            mhc_pf::instance(
                mhc_pf::Args {
                    r: 1,
                    world: 1,
                    ..Default::default()
                },
                1,
                false,
                true
            ),
            Err(Error::Shape)
        );
        assert_eq!(
            mhc_pf::instance(
                mhc_pf::Args {
                    r: 1,
                    world: 1,
                    ..Default::default()
                },
                1,
                true,
                false
            ),
            Ok(5)
        );
        assert_eq!(
            mhc_pf::instance(
                mhc_pf::Args {
                    r: 1,
                    world: 1,
                    ..Default::default()
                },
                2,
                false,
                false
            ),
            Ok(6)
        );

        assert_eq!(rg::prune_of(&[]), Ok(rg::Prune::default()));
        assert_eq!(rg::prune_of(&[0.0; 6]), Err(Error::Shape));
        let prune = rg::prune_of(&[0.5, 0.9, 1.0, 2.0, 3.0, 4.0, 5.0]).expect("prune");
        assert_eq!(prune.min_w, 0.5);
        assert_eq!(prune.on, 1);
        assert_eq!(prune.min_k, 2);

        assert_eq!(pfd::threads(0), 2 * 4 * 32);
        let [cfg, nst] = pfd::heuristic(256, 256, 8, 256, 8);
        assert!(cfg < pfd::CFGS.len());
        assert_eq!(nst, 8);
        assert_eq!(256 % (16 * pfd::CFGS[cfg][3] as usize), 0);
    }
}
