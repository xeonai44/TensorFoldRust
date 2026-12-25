//! DeepSeek-V4.1's dense EXL3 linears (mul1): linear.cu, x3seg segment tables
//! and dense3's "lanes" layout.
//!
//! Port of `zig/src/cuda/exl3_block_dense.zig` (560 lines): the pure host
//! half — dtype sizes, plans, strides, segment layouts, rotation/linear
//! tables, symbols and the LIN2 reader re-exports. The loaded kernels and
//! launches stay with the recorded device walks.

/// Upstream: `exl3_block_dense.zig:7  pub const DType`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum DType {
    F16 = 0,
    Bf16 = 1,
    F32 = 2,
}

/// Upstream: `exl3_block_dense.zig:9  pub fn dtypeSize`.
pub fn dtype_size(t: DType) -> usize {
    match t {
        DType::F16 | DType::Bf16 => 2,
        DType::F32 => 4,
    }
}

/// linear.plan: (K splits, warps a program) for a K x N layer, the shape's
/// alone (every row count one reduction).
///
/// Upstream: `exl3_block_dense.zig:19  pub fn plan`.
pub fn plan(k: usize, n: usize) -> [usize; 2] {
    let blocks = 192;
    let min_tiles = 8;
    let kt = k / 16;
    let nb = n / 128;
    let mut sk: usize = 1;
    let mut wk: usize = if nb >= 64 { 8 } else { 4 };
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

/// Words between k tiles and between 128-column blocks of a matrix in the
/// "strips" layout (both dense layouts).
///
/// Upstream: `exl3_block_dense.zig:40  pub fn strides`.
pub fn strides(k: usize, k2: u32) -> [i64; 2] {
    let tw: i64 = 4 * i64::from(k2);
    [8 * tw, (k / 16) as i64 * 8 * tw]
}

/// Upstream: `exl3_block_dense.zig:46  pub const max_seg`.
pub const MAX_SEG: usize = 8; // x3seg.cu MAXSEG
/// Upstream: `exl3_block_dense.zig:47  pub const rows_max`.
pub const ROWS_MAX: usize = 128; // fused_proj.ROWS / dense3.ROWS: rows a launch
/// Upstream: `exl3_block_dense.zig:48  pub const x3seg_k2s`.
pub const X3SEG_K2S: [u32; 6] = [4, 6, 8, 10, 12, 16];
/// Upstream: `exl3_block_dense.zig:49  pub const dense3_k2s`.
pub const DENSE3_K2S: [u32; 5] = [4, 6, 8, 10, 12];
/// Upstream: `exl3_block_dense.zig:230  const linear_k2s` (public here).
pub const LINEAR_K2S: [u32; 11] = [2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16];

/// fused_proj.Seg: one projection as the kernel sees it, and where its output
/// goes (buffer `out`, column `col`).
///
/// Upstream: `exl3_block_dense.zig:52  pub const Seg`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Seg {
    pub k: usize,
    pub n: usize,
    pub k2: u32,
    pub sk: usize,
    pub wk: usize,
    pub out: usize,
    pub col: usize,
}

impl Seg {
    /// Upstream: `exl3_block_dense.zig:62  pub fn programs`.
    pub fn programs(self) -> usize {
        (self.n / 128) * self.sk
    }
}

/// Upstream: `exl3_block_dense.zig:66  pub const Launch`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Launch {
    pub k2: u32,
    pub wk: usize,
    /// indices into the call's segments
    pub segs: [usize; MAX_SEG],
    pub count: usize,
    pub programs: usize,
    /// first program of each segment in this launch
    pub p0: [usize; MAX_SEG],
}

/// fused_proj.Layout: scratch offsets (fp16 rotated inputs, Z floats, counter
/// ints) and the launches at `m` rows.
///
/// Upstream: `exl3_block_dense.zig:76  pub const Layout`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layout {
    pub m: usize,
    pub xh_off: [usize; 64],
    pub z_off: [usize; 64],
    pub c_off: [usize; 64],
    pub xh_total: usize,
    pub z_total: usize,
    pub c_total: usize,
    pub launches: [Launch; 16],
    pub n_launches: usize,
}

impl Default for Layout {
    fn default() -> Layout {
        Layout {
            m: 0,
            xh_off: [0; 64],
            z_off: [0; 64],
            c_off: [0; 64],
            xh_total: 0,
            z_total: 0,
            c_total: 0,
            launches: [Launch::default(); 16],
            n_launches: 0,
        }
    }
}

/// Why a dense EXL3 segment layout cannot be built.
///
/// Upstream: `exl3_block_dense.zig:91  pub const Error`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Shape,
    Unsupported,
    TooMany,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::Shape => "bad dense EXL3 shape",
            Error::Unsupported => "unsupported dense EXL3 configuration",
            Error::TooMany => "too many dense EXL3 segments",
        })
    }
}

impl std::error::Error for Error {}

/// fused_proj.layout: one launch a width in first-appearance order, up to 8
/// segments; WK = the segments' largest.
///
/// Upstream: `exl3_block_dense.zig:94  pub fn layout`.
pub fn layout(segs: &[Seg], m: usize) -> Result<Layout, Error> {
    if !(1..=ROWS_MAX).contains(&m) {
        return Err(Error::Shape);
    }
    if segs.len() > 64 {
        return Err(Error::TooMany);
    }
    let mut lay = Layout {
        m,
        ..Layout::default()
    };
    for (i, s) in segs.iter().enumerate() {
        if s.k % 128 != 0
            || s.n % 128 != 0
            || s.sk < 1
            || (s.wk != 4 && s.wk != 8)
            || (s.k / 16) % (s.sk * s.wk) != 0
        {
            return Err(Error::Shape);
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
        let mut l = Launch {
            k2,
            ..Launch::default()
        };
        for (i, s) in segs.iter().enumerate() {
            if s.k2 != k2 {
                continue;
            }
            if l.count == MAX_SEG {
                if lay.n_launches == lay.launches.len() {
                    return Err(Error::TooMany);
                }
                lay.launches[lay.n_launches] = l;
                lay.n_launches += 1;
                l = Launch {
                    k2,
                    ..Launch::default()
                };
            }
            l.segs[l.count] = i;
            l.p0[l.count] = l.programs;
            l.count += 1;
            l.programs += s.programs();
            l.wk = l.wk.max(s.wk);
        }
        if lay.n_launches == lay.launches.len() {
            return Err(Error::TooMany);
        }
        lay.launches[lay.n_launches] = l;
        lay.n_launches += 1;
    }
    Ok(lay)
}

/// dense3.group_steps: k steps a load group (whole 16-byte chunks a lane).
///
/// Upstream: `exl3_block_dense.zig:135  pub fn groupSteps`.
pub fn group_steps(k2: u32) -> usize {
    if k2 == 16 {
        1
    } else {
        2
    }
}

/// x3seg.cu rot table entry (by value); R1c: with `nw` set the input is
/// rmsnorm-normed in the kernel (inv_k, eps).
///
/// Upstream: `exl3_block_dense.zig:141  pub const RotSeg`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RotSeg {
    pub x: u64,
    pub suh: u64,
    pub xh: u64,
    pub ld: i64,
    pub K: i32,
    pub x_dtype: i32,
    pub nw: u64,
    pub nw_dtype: i32,
    pub inv_k: f32,
    pub eps: f32,
}

/// Upstream: `exl3_block_dense.zig:142  pub const RotTable`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RotTable {
    pub s: [RotSeg; MAX_SEG],
    pub n: i32,
}

/// Upstream: `exl3_block_dense.zig:143  pub const LinSeg`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LinSeg {
    pub xh: u64,
    pub T: u64,
    pub stride_k: i64,
    pub stride_nb: i64,
    pub svh: u64,
    pub y: u64,
    pub Z: u64,
    pub counters: u64,
    pub K: i32,
    pub N: i32,
    pub SK: i32,
    pub wk: i32,
    pub p0: i32,
    pub ld: i32,
}

/// Upstream: `exl3_block_dense.zig:159  pub const LinTable`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LinTable {
    pub s: [LinSeg; MAX_SEG],
    pub n: i32,
}

const _: () = assert!(std::mem::size_of::<RotSeg>() == 64);
const _: () = assert!(std::mem::offset_of!(RotSeg, nw) == 40);
const _: () = assert!(std::mem::size_of::<RotTable>() == 520);
const _: () = assert!(std::mem::size_of::<LinSeg>() == 88);
const _: () = assert!(std::mem::size_of::<LinTable>() == 712);

/// One segment's buffers for a linear launch: matrix words, svh, output `y`
/// (row stride `ld` elements).
///
/// Upstream: `exl3_block_dense.zig:166  pub const SegBufs`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SegBufs {
    pub T: u64,
    pub svh: u64,
    pub y: u64,
    pub ld: usize,
}

/// One segment's rotation input: rows at x + row * ld, dtype, suh [K]; `nw`:
/// folded q_norm weight (0 for none).
///
/// Upstream: `exl3_block_dense.zig:169  pub const RotIn`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RotIn {
    pub x: u64,
    pub ld: usize,
    pub dtype: DType,
    pub suh: u64,
    pub nw: u64,
    pub nw_dtype: DType,
}

/// fp32(1 / K): the binding's `static_cast<float>(1.0 / K)`.
///
/// Upstream: `exl3_block_dense.zig:172  pub fn invK`.
pub fn inv_k(k: usize) -> f32 {
    (1.0 / k as f64) as f32
}

/// fused_proj._block's rot_in tables: one launch per 8 segments (`first` = 0,
/// 8, ...), rows at their xh offsets.
///
/// Upstream: `exl3_block_dense.zig:177  pub fn rotTable`.
pub fn rot_table(
    lay: &Layout,
    segs: &[Seg],
    ins: &[RotIn],
    first: usize,
    xh: u64,
    eps: f32,
) -> RotTable {
    let mut t = RotTable::default();
    let end = segs.len().min(first + MAX_SEG);
    t.n = (end - first) as i32;
    for (j, i) in (first..end).enumerate() {
        t.s[j] = RotSeg {
            x: ins[i].x,
            suh: ins[i].suh,
            xh: xh + 2 * lay.xh_off[i] as u64,
            ld: ins[i].ld as i64,
            K: segs[i].k as i32,
            x_dtype: ins[i].dtype as i32,
            ..RotSeg::default()
        };
        if ins[i].nw != 0 {
            t.s[j].nw = ins[i].nw;
            t.s[j].nw_dtype = ins[i].nw_dtype as i32;
            t.s[j].inv_k = inv_k(segs[i].k);
            t.s[j].eps = eps;
        }
    }
    t
}

/// dsv41_x3seg_linear_cuda / dsv41_dense3_linear_cuda's table of one launch.
///
/// Upstream: `exl3_block_dense.zig:194  pub fn linTable`.
#[allow(clippy::too_many_arguments)] // the table's fields, upstream's signature
pub fn lin_table(
    lay: &Layout,
    l: &Launch,
    segs: &[Seg],
    bufs: &[SegBufs],
    y_dtype: DType,
    xh: u64,
    z: u64,
    counters: u64,
) -> LinTable {
    let mut t = LinTable {
        n: l.count as i32,
        ..LinTable::default()
    };
    let esz = dtype_size(y_dtype) as u64;
    for (j, &i) in l.segs[..l.count].iter().enumerate() {
        let s = segs[i];
        let st = strides(s.k, s.k2);
        t.s[j] = LinSeg {
            xh: xh + 2 * lay.xh_off[i] as u64,
            T: bufs[i].T,
            stride_k: st[0],
            stride_nb: st[1],
            svh: bufs[i].svh,
            y: bufs[i].y + s.col as u64 * esz,
            Z: if s.sk > 1 {
                z + 4 * lay.z_off[i] as u64
            } else {
                0
            },
            counters: counters + 4 * lay.c_off[i] as u64,
            K: s.k as i32,
            N: s.n as i32,
            SK: s.sk as i32,
            wk: s.wk as i32,
            p0: l.p0[j] as i32,
            ld: bufs[i].ld as i32,
        };
    }
    t
}

/// Upstream: `exl3_block_dense.zig:243-247` LIN2 reader re-exports.
pub use crate::exl3_block_lin2::{
    cluster_splits, lin2_cluster, lin2_mode, lin2_mode_wk, two_tile, Lin2Mode,
};

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors exl3_block_dense.zig:465: linear.plan as upstream.
    #[test]
    fn linear_plan_as_upstream() {
        // wide layers: 8 warps, no split; narrow ones split K until 8 k tiles a warp would not hold
        assert_eq!(plan(1024, 128 * 64), [1, 8]);
        assert_eq!(plan(4096, 1024), [8, 4]);
        assert_eq!(plan(512, 4096), [1, 4]);
        assert_eq!(dtype_size(DType::F16), 2);
        assert_eq!(dtype_size(DType::F32), 4);
        assert_eq!(group_steps(16), 1);
        assert_eq!(group_steps(12), 2);
    }

    /// Mirrors exl3_block_dense.zig:472: rot_in tables: one launch a group of
    /// 8, xh offsets from the layout.
    #[test]
    fn rot_in_tables_one_launch_a_group_of_8_xh_offsets_from_the_layout() {
        let mut segs = [Seg {
            k: 1024,
            n: 256,
            k2: 10,
            sk: 1,
            wk: 4,
            ..Seg::default()
        }; 10];
        let mut ins = [RotIn {
            x: 0,
            ld: 1024,
            dtype: DType::Bf16,
            suh: 0,
            nw: 0,
            nw_dtype: DType::Bf16,
        }; 10];
        for i in 0..10 {
            segs[i] = Seg {
                k: 1024,
                n: 256,
                k2: 10,
                sk: 1,
                wk: 4,
                ..Seg::default()
            };
            ins[i] = RotIn {
                x: 0x1000 * (i as u64 + 1),
                ld: 1024,
                dtype: DType::Bf16,
                suh: 0x100 * (i as u64 + 1),
                nw: 0,
                nw_dtype: DType::Bf16,
            };
        }
        let lay = layout(&segs, 2).expect("layout");
        let t0 = rot_table(&lay, &segs, &ins, 0, 0x10000, 0.0);
        let t1 = rot_table(&lay, &segs, &ins, 8, 0x10000, 0.0);
        assert_eq!(t0.n, 8);
        assert_eq!(t1.n, 2);
        assert_eq!(
            t1.s[0].xh,
            0x10000 + 2 * 8 * 2 * 1024
        );
        assert_eq!(t1.s[1].x_dtype, DType::Bf16 as i32);
        assert_eq!(inv_k(1024), (1.0 / 1024.0) as f32);
    }

    /// Mirrors exl3_block_dense.zig:488: fused_proj.layout: offsets, one
    /// launch a width, 8 segments a launch.
    #[test]
    fn fused_proj_layout_offsets_one_launch_a_width_8_segments_a_launch() {
        let segs = [
            Seg {
                k: 4096,
                n: 1024,
                k2: 10,
                sk: 4,
                wk: 4,
                out: 0,
                col: 0,
            },
            Seg {
                k: 4096,
                n: 512,
                k2: 12,
                sk: 8,
                wk: 4,
                out: 1,
                col: 0,
            },
            Seg {
                k: 4096,
                n: 256,
                k2: 10,
                sk: 8,
                wk: 8,
                out: 0,
                col: 1024,
            },
        ];
        let lay = layout(&segs, 3).expect("layout");
        assert_eq!(lay.xh_total, 3 * 4096 * 3);
        assert_eq!(
            lay.z_total,
            4 * 3 * 1024 + 8 * 3 * 512 + 8 * 3 * 256
        );
        assert_eq!(lay.c_total, 8 * (8 + 4 + 2));
        assert_eq!(lay.n_launches, 2);
        let l0 = lay.launches[0];
        assert_eq!(l0.k2, 10);
        assert_eq!(l0.wk, 8);
        assert_eq!(&l0.segs[..l0.count], &[0, 2]);
        assert_eq!(&l0.p0[..l0.count], &[0, 32]);
        assert_eq!(l0.programs, 32 + 16);
        assert_eq!(layout(&segs, 129), Err(Error::Shape));
    }

    /// Port-added: the linear table carries the layout offsets, strides,
    /// output column and zeroed Z when the segment does not split.
    #[test]
    fn port_added_linear_table_keeps_offsets_strides_and_columns() {
        let segs = [Seg {
            k: 4096,
            n: 512,
            k2: 10,
            sk: 4,
            wk: 4,
            out: 0,
            col: 3,
        }];
        let lay = layout(&segs, 2).expect("layout");
        let bufs = [SegBufs {
            T: 0x10,
            svh: 0x20,
            y: 0x40,
            ld: 512,
        }];
        let t = lin_table(
            &lay,
            &lay.launches[0],
            &segs,
            &bufs,
            DType::Bf16,
            0x1000,
            0x2000,
            0x3000,
        );
        assert_eq!(t.n, 1);
        assert_eq!(t.s[0].xh, 0x1000);
        assert_eq!(t.s[0].stride_k, strides(4096, 10)[0]);
        assert_eq!(t.s[0].y, 0x40 + 3 * 2);
        assert_eq!(t.s[0].Z, 0x2000);
        assert_eq!(t.s[0].counters, 0x3000);
        assert_eq!(t.s[0].N, 512);
        assert_eq!(t.s[0].SK, 4);
        assert_eq!(t.s[0].ld, 512);
        assert_eq!(lin_table(&lay, &lay.launches[0], &segs, &bufs, DType::F32, 0, 0, 0).s[0].y, 0x40 + 3 * 4);
    }
}
