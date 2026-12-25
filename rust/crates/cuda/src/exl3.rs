//! The EXL3 decode-row linear (exl3/linear.cu's device code): the plan, a
//! layer's tensors, and the two kernels.
//!
//! Port of `zig/src/cuda/exl3.zig` (584 lines): the pure host half — planned
//! rows, strides, variants and names, column views, scratch bytes, grouped
//! eligibility and the candidate shape check. The loaded kernels and launches
//! stay with the recorded device walks.

use crate::exl3_candidate as candidate;
use crate::exl3_midm;

/// x's and y's element types (linear.cu DType).
///
/// Upstream: `exl3.zig:12  pub const DType`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum DType {
    F16 = 0,
    Bf16 = 1,
    F32 = 2,
}

/// The three codebooks (exl3_format.zig's, numbered as the kernel's).
///
/// Upstream: `exl3.zig:15  pub const Codebook`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Codebook {
    Inst3 = 0,
    Mcg = 1,
    Mul1 = 2,
}

impl Codebook {
    /// The candidate module's u32 copy of this codebook.
    pub fn candidate(self) -> candidate::Codebook {
        match self {
            Codebook::Inst3 => candidate::Codebook::Inst3,
            Codebook::Mcg => candidate::Codebook::Mcg,
            Codebook::Mul1 => candidate::Codebook::Mul1,
        }
    }
}

/// One compiled kernel: 2 * bits halves, a codebook, and the warps one block
/// runs.
///
/// Upstream: `exl3.zig:18  pub const Variant`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Variant {
    pub halves: u32,
    pub codebook: Codebook,
    pub warps: u32,
}

const fn build_variants() -> [Variant; 90] {
    let mut vs = [Variant {
        halves: 0,
        codebook: Codebook::Inst3,
        warps: 0,
    }; 90];
    let mut i = 0usize;
    let counts = [4u32, 8, 2]; // 2 last: the 4- and 8-warp indices stay as they were
    let mut wi = 0;
    while wi < counts.len() {
        let warps = counts[wi];
        let cbs = [Codebook::Mul1, Codebook::Mcg, Codebook::Inst3];
        let mut ci = 0;
        while ci < cbs.len() {
            let cb = cbs[ci];
            let mut halves = 2u32;
            while halves <= 16 {
                vs[i] = Variant {
                    halves,
                    codebook: cb,
                    warps,
                };
                i += 1;
                halves += 2;
            }
            if (cb as u8) != Codebook::Mul1 as u8 {
                ci += 1;
                continue;
            }
            halves = 3;
            while halves <= 13 {
                vs[i] = Variant {
                    halves,
                    codebook: cb,
                    warps,
                };
                i += 1;
                halves += 2;
            }
            ci += 1;
        }
        wi += 1;
    }
    vs
}

/// Every instantiation of exl3_linear.cu: every width (whole bits, the mul1
/// half steps), 2, 4 and 8 warps.
///
/// Upstream: `exl3.zig:24  pub const variants`.
pub const VARIANTS: [Variant; 90] = build_variants();

/// The kernel's extern "C" name for an instantiation
/// (linear.cu's TF_EXL3_LINEAR macro).
///
/// Upstream: `exl3.zig:51  pub fn symbol`.
pub fn symbol(halves: u32, codebook: Codebook, warps: u32) -> String {
    format!(
        "tf_exl3_linear_{}_{}_{}",
        halves, codebook as u8, warps
    )
}

/// Upstream: `exl3.zig:55  pub const rot_in_symbol`.
pub const ROT_IN_SYMBOL: &str = "tf_exl3_rot_in";

/// Upstream: `exl3.zig:66  pub fn variantIndex`.
pub fn variant_index(halves: u32, codebook: Codebook, warps: u32) -> Option<usize> {
    VARIANTS
        .iter()
        .position(|v| v.halves == halves && v.codebook == codebook && v.warps == warps)
}

/// From this many 128-column blocks a shape plans one K split, so a view that
/// wide keeps the whole matrix's bits.
///
/// Upstream: `exl3.zig:74  pub const wide_blocks`.
pub const WIDE_BLOCKS: usize = 64;

/// The kernel matmul launches after the rotation: a linear_wc, a mid-M kernel
/// or the linear, by index.
///
/// Upstream: `exl3.zig:77  pub const Pick`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pick {
    Wc(usize),
    Mpg(usize),
    Linear(usize),
}

/// matmul's choice for m rows of `w` (None: no kernel for its width); a
/// family's fixed plan keeps the linear.
///
/// Upstream: `exl3.zig:80  pub fn pick`.
pub fn pick(w: Weight, m: usize, midm: bool, use_wc: bool, min_rows: usize) -> Option<Pick> {
    let p = plan_of(w);
    let idx = variant_index(w.halves, w.codebook, p.wk)?;
    if !midm || w.sk != 0 {
        return Some(Pick::Linear(idx));
    }
    if use_wc {
        if let Some(wi) = exl3_midm::wc_pick(w, m, p.sk, p.wk, min_rows) {
            return Some(Pick::Wc(wi));
        }
    }
    // 17-48 rows: 16-row groups; 49-128: 32-row groups, each group's tiles
    // decoded once (linear.cu's dispatch)
    if m >= min_rows {
        if let Some(mi) = exl3_midm::mpg_index(
            w.halves,
            w.codebook,
            p.wk,
            if m > 48 { 2 } else { 1 },
        ) {
            return Some(Pick::Mpg(mi));
        }
    }
    Some(Pick::Linear(idx))
}

/// A shape's K splits and warps a program.
///
/// Upstream: `exl3.zig:91  pub fn plan`'s anonymous result.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Plan {
    pub sk: u32,
    pub wk: u32,
}

/// What one shape launches, from the shape alone so a row's bits never depend
/// on the row count (linear.py plan).
///
/// Upstream: `exl3.zig:91  pub fn plan`.
pub fn plan(k: usize, n: usize, blocks: usize, min_tiles: usize) -> Plan {
    let kt = k / 16;
    let nb = n / 128;
    let mut sk: usize = 1;
    let mut wk: usize = if nb >= WIDE_BLOCKS { 8 } else { 4 };
    if nb < WIDE_BLOCKS {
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
    Plan {
        sk: sk as u32,
        wk: wk as u32,
    }
}

/// Words between k tiles and 128-column blocks of one layout: strips
/// [N/128, K/16, 8, W] or stored [K/16, N/16, W].
///
/// Upstream: `exl3.zig:106  pub fn strides`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Strides {
    pub k: usize,
    pub nb: usize,
}

/// Upstream: `exl3.zig:106  pub fn strides`.
pub fn strides(k: usize, n: usize, halves: usize, strips: bool) -> Strides {
    let words = halves * 4;
    if strips {
        Strides {
            k: 8 * words,
            nb: (k / 16) * 8 * words,
        }
    } else {
        Strides {
            k: (n / 16) * words,
            nb: 8 * words,
        }
    }
}

/// Why an EXL3 weight or call cannot be taken.
///
/// Upstream: `exl3.zig`'s error names (`Exl3Shape`, `UnsupportedExl3Width`,
/// `Exl3Scratch`, `Exl3Group`, `CandidateFormat`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Exl3Shape,
    UnsupportedExl3Width,
    Exl3Scratch,
    Exl3Group,
    CandidateFormat,
    InvalidExl3Matrix,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::Exl3Shape => "EXL3 shape refused",
            Error::UnsupportedExl3Width => "no EXL3 kernel for this width",
            Error::Exl3Scratch => "EXL3 split partials are missing",
            Error::Exl3Group => "weights do not form an EXL3 group launch",
            Error::CandidateFormat => "layout cannot be represented by the candidate kernels",
            Error::InvalidExl3Matrix => "invalid EXL3 matrix shape",
        })
    }
}

impl std::error::Error for Error {}

/// One layer's tensors on the device: the trellis words, the Hadamard scales,
/// the optional bias, shape and layout.
///
/// Upstream: `exl3.zig:112  pub const Weight`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Weight {
    /// u32 words, `stride_k` and `stride_nb` apart
    pub trellis: u64,
    /// fp16 [k]
    pub suh: u64,
    /// fp16 [n]
    pub svh: u64,
    /// fp16 [n], 0 when the layer has none
    pub bias: u64,
    pub k: u32,
    pub n: u32,
    /// 2 * bits, odd for the mul1 half steps
    pub halves: u32,
    pub codebook: Codebook,
    pub stride_k: u64,
    pub stride_nb: u64,
    /// the K splits and warps a program the family fixed for this shape; 0: plan()'s
    pub sk: u32,
    pub wk: u32,
}

impl Weight {
    /// Columns [from, from + n) as a view of the stored matrix: whole
    /// 128-column blocks, the parent's strides.
    ///
    /// Upstream: `exl3.zig:130  pub fn columns`.
    pub fn columns(&self, from: u32, n: u32) -> Result<Weight, Error> {
        if from % 128 != 0
            || n % 128 != 0
            || n == 0
            || u64::from(from) + u64::from(n) > u64::from(self.n)
        {
            return Err(Error::Exl3Shape);
        }
        let mut v = *self;
        v.n = n;
        v.sk = 0; // a narrower view plans as its own shape
        v.wk = 0;
        v.trellis = self.trellis + u64::from(from / 128) * self.stride_nb * 4;
        v.svh = self.svh + u64::from(from) * 2;
        if self.bias != 0 {
            v.bias = self.bias + u64::from(from) * 2;
        }
        Ok(v)
    }

    /// `columns` that launches the parent's (sk, wk) as it plans for the whole
    /// matrix, so each column keeps its bits.
    ///
    /// Upstream: `exl3.zig:143  pub fn pinnedColumns`.
    pub fn pinned_columns(&self, from: u32, n: u32) -> Result<Weight, Error> {
        let mut v = self.columns(from, n)?;
        let p = plan_of(*self);
        v.sk = p.sk;
        v.wk = p.wk;
        Ok(v)
    }
}

/// A weight's launch: the family's fixed (sk, wk) when given, else plan()'s;
/// either is the shape's alone.
///
/// Upstream: `exl3.zig:153  pub fn planOf`.
pub fn plan_of(w: Weight) -> Plan {
    if w.sk != 0 {
        return Plan { sk: w.sk, wk: w.wk };
    }
    plan(w.k as usize, w.n as usize, 192, 8)
}

/// The module's host-side `Linear` knobs (the loaded functions are device-only).
///
/// Upstream: `exl3.zig:167  pub const Linear`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Linear {
    /// 17-128 rows on the mid-M kernels where a width has them
    pub midm: bool,
    /// 17-128 rows of 4- and 6-bit mul1 layers on linear_wc
    pub use_wc: bool,
    /// the least rows the mid-M kernels and linear_wc take
    pub min_rows: usize,
    /// programmatic dependent launch for rotations and decode-row linears
    pub pdl: bool,
}

impl Default for Linear {
    fn default() -> Linear {
        Linear {
            midm: true,
            use_wc: true,
            min_rows: 17,
            pdl: true,
        }
    }
}

impl Linear {
    /// Shared bytes one call needs: WK * min(m, 8) * 128 floats of warp sums,
    /// at most 32 KB.
    ///
    /// Upstream: `exl3.zig:212  Linear.sharedBytes`.
    pub fn shared_bytes(w: Weight, m: usize) -> u32 {
        let p = plan_of(w);
        p.wk * m.min(8) as u32 * 128 * 4
    }

    /// Split partials one call needs (fp32 [sk, m, n]) when the plan splits K,
    /// else 0.
    ///
    /// Upstream: `exl3.zig:218  Linear.zBytes`.
    pub fn z_bytes(w: Weight, m: usize) -> usize {
        let p = plan_of(w);
        if p.sk > 1 {
            p.sk as usize * m * w.n as usize * 4
        } else {
            0
        }
    }

    /// Counter bytes one call needs: per pass and block, zeroed (fill8(0),
    /// never zeros()).
    ///
    /// Upstream: `exl3.zig:224  Linear.counterBytes`.
    pub fn counter_bytes(w: Weight) -> usize {
        8 * (w.n as usize / 128) * 4
    }

    /// The shape and scratch refusals `matmul` makes before any launch.
    ///
    /// Upstream: `exl3.zig:229  Linear.matmul` (its refusal prefix).
    pub fn check_matmul(&self, w: Weight, m: usize, z: u64) -> Result<Pick, Error> {
        if !(1..=128).contains(&m) {
            return Err(Error::Exl3Shape);
        }
        if w.k % 128 != 0 || w.n % 128 != 0 {
            return Err(Error::Exl3Shape);
        }
        let p = plan_of(w);
        if (w.k / 16) % (p.sk * p.wk) != 0 {
            return Err(Error::Exl3Shape);
        }
        let how = pick(w, m, self.midm, self.use_wc, self.min_rows)
            .ok_or(Error::UnsupportedExl3Width)?;
        if p.sk > 1 && z == 0 {
            return Err(Error::Exl3Scratch);
        }
        Ok(how)
    }
}

/// Members one group launch takes: 2 or 3 4-bit mul1 layers of one K and one
/// warp count, at 1 to 16 rows.
///
/// Upstream: `exl3.zig:327  pub fn groupable`.
pub fn groupable(ws: &[Weight], m: usize) -> bool {
    if !(2..=3).contains(&ws.len()) || !(1..=16).contains(&m) {
        return false;
    }
    let wk = plan_of(ws[0]).wk;
    if wk != 4 && wk != 8 {
        return false;
    }
    for w in ws {
        if w.halves != 8
            || w.codebook != Codebook::Mul1
            || w.k != ws[0].k
            || plan_of(*w).wk != wk
        {
            return false;
        }
        let p = plan_of(*w);
        if w.k % 128 != 0
            || w.n % 128 != 0
            || (w.k / 16) % (p.sk * p.wk) != 0
        {
            return false;
        }
    }
    true
}

/// A weight's candidate representation (exl3.cu's `Matrix`), refused when the
/// layout cannot be represented.
///
/// Upstream: `exl3.zig:424  Dense.candidateWeight`.
pub fn candidate_weight(w: Weight) -> Result<candidate::Matrix, Error> {
    let st = strides(w.k as usize, w.n as usize, w.halves as usize, false);
    if w.halves % 2 != 0
        || w.bias != 0
        || w.stride_k != st.k as u64
        || w.stride_nb != st.nb as u64
    {
        return Err(Error::CandidateFormat);
    }
    let m = candidate::Matrix {
        trellis: w.trellis,
        suh: w.suh,
        svh: w.svh,
        k: w.k as usize,
        n: w.n as usize,
        bits: w.halves / 2,
        codebook: w.codebook.candidate(),
    };
    m.check().map_err(|_| Error::InvalidExl3Matrix)?;
    Ok(m)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors exl3.zig:476: the plan matches linear.py's for known shapes.
    #[test]
    fn the_plan_matches_linear_pys_for_known_shapes() {
        assert_eq!(
            plan(4096, 1024, 192, 8),
            Plan { sk: 8, wk: 4 }
        );
        assert_eq!(
            plan(1024, 4096, 192, 8),
            Plan { sk: 2, wk: 4 }
        );
        assert_eq!(
            plan(2048, 512, 192, 8),
            Plan { sk: 4, wk: 4 }
        );
        assert_eq!(
            plan(512, 1024, 192, 8),
            Plan { sk: 1, wk: 4 }
        );
        assert_eq!(
            plan(512, 512, 192, 8),
            Plan { sk: 1, wk: 4 }
        );
        assert_eq!(
            plan(2048, 4096, 192, 8),
            Plan { sk: 4, wk: 4 }
        );
    }

    /// Mirrors exl3.zig:485: the stored and strips strides of one layout.
    #[test]
    fn the_stored_and_strips_strides_of_one_layout() {
        assert_eq!(
            strides(4096, 2048, 8, false),
            Strides { k: 4096, nb: 256 }
        );
        assert_eq!(
            strides(4096, 2048, 8, true),
            Strides { k: 256, nb: 65536 }
        );
    }

    /// Mirrors exl3.zig:490: every variant's symbol is its instantiation's
    /// name.
    #[test]
    fn every_variants_symbol_is_its_instantiations_name() {
        assert_eq!(symbol(8, Codebook::Mul1, 4), "tf_exl3_linear_8_2_4");
        assert_eq!(symbol(7, Codebook::Mul1, 8), "tf_exl3_linear_7_2_8");
        assert_eq!(symbol(8, Codebook::Inst3, 4), "tf_exl3_linear_8_0_4");
        assert_eq!(variant_index(12, Codebook::Mul1, 4), Some(5));
        assert_eq!(variant_index(6, Codebook::Mul1, 4), Some(2));
        assert_eq!(variant_index(3, Codebook::Mcg, 4), None); // the half steps are mul1's alone
        assert_eq!(VARIANTS.len(), 90);
        for (i, v) in VARIANTS.iter().enumerate() {
            assert_eq!(
                variant_index(v.halves, v.codebook, v.warps),
                Some(i)
            );
            let s = symbol(v.halves, v.codebook, v.warps);
            assert!(s.starts_with("tf_exl3_linear_"));
        }
        assert_eq!(ROT_IN_SYMBOL, "tf_exl3_rot_in");
        assert_eq!(WIDE_BLOCKS, 64);
    }

    /// Mirrors exl3.zig:499: matmul refuses shapes the loader would refuse,
    /// before any launch.
    #[test]
    fn matmul_refuses_shapes_the_loader_would_refuse_before_any_launch() {
        let l = Linear::default();
        let st = strides(4096, 1024, 8, false);
        let w = Weight {
            trellis: 0,
            suh: 0,
            svh: 0,
            bias: 0,
            k: 4096,
            n: 1024,
            halves: 8,
            codebook: Codebook::Mul1,
            stride_k: st.k as u64,
            stride_nb: st.nb as u64,
            sk: 0,
            wk: 0,
        };
        assert_eq!(l.check_matmul(w, 0, 0), Err(Error::Exl3Shape));
        assert_eq!(l.check_matmul(w, 129, 0), Err(Error::Exl3Shape));
        let mut kbad = w;
        kbad.k = 144; // k % 16 == 0 but not a multiple of 128
        assert_eq!(l.check_matmul(kbad, 8, 0), Err(Error::Exl3Shape));
        let mut nbad = w;
        nbad.n = 100;
        assert_eq!(l.check_matmul(nbad, 8, 0), Err(Error::Exl3Shape));
        assert_eq!(l.check_matmul(w, 8, 0), Err(Error::Exl3Scratch)); // plan(4096, 1024) splits K
    }

    /// Mirrors exl3.zig:530: a column view keeps the parent's strides and
    /// moves to its first 128-column block.
    #[test]
    fn a_column_view_keeps_the_parents_strides_and_moves_to_its_first_128_column_block() {
        for strips in [false, true] {
            let st = strides(256, 1024, 6, strips);
            let w = Weight {
                trellis: 0x1000,
                suh: 0x2000,
                svh: 0x3000,
                bias: 0x4000,
                k: 256,
                n: 1024,
                halves: 6,
                codebook: Codebook::Mul1,
                stride_k: st.k as u64,
                stride_nb: st.nb as u64,
                sk: 0,
                wk: 0,
            };
            let v = w.columns(384, 512).expect("columns");
            assert_eq!(v.n, 512);
            assert_eq!(v.trellis, w.trellis + 3 * st.nb as u64 * 4);
            assert_eq!(v.svh, w.svh + 384 * 2);
            assert_eq!(v.bias, w.bias + 384 * 2);
            assert_eq!(v.suh, w.suh);
            assert_eq!(v.stride_k, w.stride_k);
            assert_eq!(v.stride_nb, w.stride_nb);
            assert_eq!(w.columns(0, 1024).expect("columns"), w);
            assert_eq!(w.columns(64, 128), Err(Error::Exl3Shape));
            assert_eq!(w.columns(0, 192), Err(Error::Exl3Shape));
            assert_eq!(w.columns(896, 256), Err(Error::Exl3Shape));
            assert_eq!(w.pinned_columns(0, 1024).expect("pinned").sk, plan_of(w).sk);
        }
    }

    /// Mirrors exl3.zig:566: candidate selection refuses layouts it cannot
    /// represent.
    #[test]
    fn candidate_selection_refuses_layouts_it_cannot_represent() {
        let st = strides(128, 256, 8, false);
        let mut w = Weight {
            trellis: 1,
            suh: 2,
            svh: 3,
            bias: 0,
            k: 128,
            n: 256,
            halves: 8,
            codebook: Codebook::Mcg,
            stride_k: st.k as u64,
            stride_nb: st.nb as u64,
            sk: 0,
            wk: 0,
        };
        assert_eq!(candidate_weight(w).expect("candidate").bits, 4);
        w.halves = 7;
        assert_eq!(candidate_weight(w), Err(Error::CandidateFormat));
        w.halves = 8;
        w.bias = 4;
        assert_eq!(candidate_weight(w), Err(Error::CandidateFormat));
        w.bias = 0;
        w.stride_k = 0;
        assert_eq!(candidate_weight(w), Err(Error::CandidateFormat));
    }

    /// Port-added: the host sizing helpers and group eligibility follow the
    /// plan; pick dispatches wc and mid-M only for mid-M-eligible weights.
    #[test]
    fn port_added_host_sizing_grouping_and_pick_follow_the_plan() {
        let st = strides(4096, 1024, 8, false);
        let w = Weight {
            trellis: 0,
            suh: 0,
            svh: 0,
            bias: 0,
            k: 4096,
            n: 1024,
            halves: 8,
            codebook: Codebook::Mul1,
            stride_k: st.k as u64,
            stride_nb: st.nb as u64,
            sk: 0,
            wk: 0,
        };
        let p = plan_of(w);
        assert_eq!(Linear::shared_bytes(w, 8), p.wk * 8 * 128 * 4);
        assert_eq!(Linear::shared_bytes(w, 32), p.wk * 8 * 128 * 4);
        assert_eq!(Linear::z_bytes(w, 8), p.sk as usize * 8 * 1024 * 4);
        assert_eq!(Linear::counter_bytes(w), 8 * 8 * 4);
        assert_eq!(pick(w, 1, true, true, 17), Some(Pick::Linear(variant_index(8, Codebook::Mul1, 4).unwrap())));
        assert!(groupable(&[w, w], 1));
        let mut other = w;
        other.codebook = Codebook::Mcg;
        assert!(!groupable(&[w, other], 1)); // only 4-bit mul1 layers group
        let mut g = w;
        g.k = 1024;
        g.n = 1024;
        g.stride_k = strides(1024, 1024, 8, false).k as u64;
        g.stride_nb = strides(1024, 1024, 8, false).nb as u64;
        assert!(groupable(&[g, g], 16));
        assert!(!groupable(&[g, g], 17));
        let mut odd = g;
        odd.halves = 12;
        assert!(!groupable(&[g, odd], 1));
    }
}
