//! Inkling 2's glue kernels (inkling2/ops.cu): embedding, residual mix, row
//! dots, router, SwiGLU epilogue, convs.
//!
//! Port of `zig/src/families/inkling2/ops.zig` (286 lines). The host
//! argument records, layout checks, router/mix validation and rowdot kernel
//! selection rules are ported; the CUDA `Kernels` table and all launches stay
//! documented GPU/runtime gaps.

use crate::config;

pub const MAX_BLOCKS: usize = config::MAX_BLOCKS;
pub const MAX_QUERIES: usize = 3;

/// Why a glue launch was refused on the host.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Inkling2MixWidth,
    Inkling2MixRoles,
    Inkling2RouterShape,
    Inkling2ConvShape,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::Inkling2MixWidth => "Inkling2MixWidth",
            Error::Inkling2MixRoles => "Inkling2MixRoles",
            Error::Inkling2RouterShape => "Inkling2RouterShape",
            Error::Inkling2ConvShape => "Inkling2ConvShape",
        })
    }
}

impl std::error::Error for Error {}

pub type Result<T> = std::result::Result<T, Error>;

/// ops.cu's MixArgs, field for field (upstream `ops.zig:10  pub const MixArgs`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct MixArgs {
    pub blocks: [u64; MAX_BLOCKS],
    pub partial: u64,
    pub query: u64,
    pub norm: [u64; MAX_QUERIES],
    pub out: u64,
    pub n_blocks: i32,
    pub partial_bf16: i32,
    pub nq: i32,
    pub rows: i32,
    pub c: i32,
    pub eps: f32,
}

/// ops.cu's ConvArgs, field for field (upstream `ops.zig:25  pub const ConvArgs`).
/// The field upstream names `dyn` is `dyn_` here because `dyn` is a Rust
/// keyword.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ConvArgs {
    pub x: u64,
    pub state: u64,
    pub w: u64,
    pub dyn_: u64,
    pub base: u64,
    pub resid: u64,
    pub out: u64,
    pub segs: u64,
    pub hist: u64,
    pub part_stride: i64,
    pub state_stride: i64,
    pub parts: i32,
    pub x_bf16: i32,
    pub round_in: i32,
    pub heads: i32,
    pub c: i32,
    pub rows: i32,
    pub mode: i32,
}

impl Default for ConvArgs {
    fn default() -> Self {
        ConvArgs {
            x: 0,
            state: 0,
            w: 0,
            dyn_: 0,
            base: 0,
            resid: 0,
            out: 0,
            segs: 0,
            hist: 0,
            part_stride: 0,
            state_stride: 0,
            parts: 1,
            x_bf16: 0,
            round_in: 0,
            heads: 1,
            c: 0,
            rows: 0,
            mode: 0,
        }
    }
}

/// ops.cu's RewindSite: a conv site's slot-0 state, byte offsets of its rows
/// in a hist and in a slot's backup, its C
/// (upstream `ops.zig:195  pub const RewindSite`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RewindSite {
    pub state: u64,
    pub hist: i64,
    pub backup: i64,
    pub c: i32,
    pub pad: i32,
}

/// ops.cu's Ink2Words: a link step's header and ids, passed by value
/// (upstream `ops.zig:254  pub const Words`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Words {
    pub w: [u32; 96],
}

impl Default for Words {
    fn default() -> Self {
        Words { w: [0; 96] }
    }
}

/// `mix`'s host check: the width must keep the 512-column cache and
/// 16-byte copies (upstream `ops.zig:124`).
///
/// # Errors
/// [`Error::Inkling2MixWidth`].
pub fn check_mix(m: &MixArgs) -> Result<()> {
    if m.c > 10 * 512 || m.c.rem_euclid(128) != 0 {
        return Err(Error::Inkling2MixWidth);
    }
    Ok(())
}

/// Whether `mix` takes the wide `mix_rows` kernel
/// (upstream `ops.zig:127`).
#[must_use]
pub fn mix_uses_rows(rows: i32) -> bool {
    rows > 16
}

/// `mixRoles`' host check (upstream `ops.zig:132-133`).
///
/// # Errors
/// [`Error::Inkling2MixRoles`].
pub fn check_mix_roles(roles: &[MixArgs]) -> Result<()> {
    if roles.is_empty() || roles.len() > MAX_QUERIES {
        return Err(Error::Inkling2MixRoles);
    }
    for m in roles {
        if m.rows != roles[0].rows || m.c > 10 * 512 || m.c.rem_euclid(128) != 0 {
            return Err(Error::Inkling2MixRoles);
        }
    }
    Ok(())
}

/// Whether `mixRoles` batches all roles in one launch (`true`) or falls back
/// to a `mix` launch per role (`false`) (upstream `ops.zig:134`).
#[must_use]
pub fn mix_roles_batched(roles: &[MixArgs]) -> bool {
    !roles.is_empty() && roles[0].rows <= 16
}

/// Tiles: fp32 outs from 32 rows, bf16 outs past 128 rows (prompt chunks) and
/// 32+ outputs; both need 16-byte bases
/// (upstream `ops.zig:146  fn tiled`).
#[must_use]
pub fn tiled(rows: usize, j: usize, c: usize, x: u64, w: u64, out_bf16: bool) -> bool {
    if c % 128 != 0 || x % 16 != 0 || w % 16 != 0 {
        return false;
    }
    if !out_bf16 {
        return rows >= 32;
    }
    rows >= 129 && j >= 32
}

/// Weights of 8 MiB and up (attention gate, wo, the head) stream 512-byte row
/// copies; the choice reads no row count
/// (upstream `ops.zig:153  fn streamed`).
#[must_use]
pub fn streamed(j: usize, c: usize, x: u64, w: u64) -> bool {
    j * c * 2 >= 8 << 20 && c % 8 == 0 && x % 16 == 0 && w % 16 == 0
}

/// Which rowdot kernel a call takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RowdotPath {
    Tiles,
    Stream,
    Plain,
}

/// Host planning of one `rowdot` launch
/// (upstream `ops.zig:158  pub fn rowdot`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RowdotPlan {
    pub path: RowdotPath,
    pub out_bf16: bool,
    pub sigmoid: bool,
    pub values: [i32; 8],
    pub groups: [u32; 3],
    pub threads: u32,
}

/// The kernel selection, words and dispatch sizes for `rowdot`.
///
/// # Errors
/// [`Error::Inkling2RouterShape`] when a shader word or grid overflows i32.
pub fn rowdot_plan(
    rows: usize,
    j: usize,
    c: usize,
    x: u64,
    w: u64,
    out_bf16: bool,
    sigmoid: bool,
) -> Result<RowdotPlan> {
    let i32_of = |v: usize| i32::try_from(v).map_err(|_| Error::Inkling2RouterShape);
    if tiled(rows, j, c, x, w, out_bf16) {
        let values = [
            i32_of(rows)?,
            i32_of(j)?,
            i32_of(c)?,
            i32::from(sigmoid),
            0,
            0,
            0,
            0,
        ];
        return Ok(RowdotPlan {
            path: RowdotPath::Tiles,
            out_bf16,
            sigmoid,
            values,
            groups: [rows.div_ceil(32) as u32, j.div_ceil(16) as u32, 1],
            threads: 256,
        });
    }
    if streamed(j, c, x, w) {
        let values = [
            i32_of(rows)?,
            i32_of(j)?,
            i32_of(c)?,
            i32::from(out_bf16),
            i32::from(sigmoid),
            0,
            0,
            0,
        ];
        return Ok(RowdotPlan {
            path: RowdotPath::Stream,
            out_bf16,
            sigmoid,
            values,
            groups: [rows.div_ceil(8) as u32, j.div_ceil(8) as u32, 1],
            threads: 128,
        });
    }
    let values = [
        i32_of(j)?,
        i32_of(c)?,
        i32::from(out_bf16),
        i32::from(sigmoid),
        0,
        0,
        0,
        0,
    ];
    Ok(RowdotPlan {
        path: RowdotPath::Plain,
        out_bf16,
        sigmoid,
        values,
        groups: [rows as u32, j.div_ceil(8) as u32, 1],
        threads: 256,
    })
}

/// `topk`'s host shape check (upstream `ops.zig:176`).
///
/// # Errors
/// [`Error::Inkling2RouterShape`].
pub fn check_topk(experts: usize, top: usize) -> Result<()> {
    if experts > 512 * 8 || top > 32 {
        return Err(Error::Inkling2RouterShape);
    }
    Ok(())
}

/// `conv`'s grid: a stream's rows in blocks of 32, its width in blocks of
/// 128 (upstream `ops.zig:190-191`).
///
/// # Errors
/// [`Error::Inkling2ConvShape`] for a non-positive row count or width.
pub fn conv_grid(c: &ConvArgs, streams: usize) -> Result<[u32; 3]> {
    if c.rows <= 0 || c.c <= 0 {
        return Err(Error::Inkling2ConvShape);
    }
    let z = ((c.rows + 31) / 32) as u32;
    let x = ((c.c + 127) / 128) as u32;
    Ok([x, streams as u32, z])
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `ops.zig:265  test "ops: the argument structs keep ops.cu's layouts"`.
    #[test]
    fn ops_the_argument_structs_keep_ops_cus_layouts() {
        assert_eq!(
            8 * 8 + 8 + 8 + 3 * 8 + 8 + 6 * 4,
            std::mem::size_of::<MixArgs>()
        );
        assert_eq!(
            9 * 8 + 2 * 8 + 7 * 4 + 4,
            std::mem::size_of::<ConvArgs>()
        );
        assert_eq!(32, std::mem::size_of::<RewindSite>());
    }

    /// Mirrors `ops.zig:271  test "ops.rowdot: which calls take the tile kernels"`.
    #[test]
    fn ops_rowdot_which_calls_take_the_tile_kernels() {
        assert!(!tiled(128, 384, 2304, 0, 0, true)); // a decode round keeps tf_ink2_rowdot
        assert!(tiled(129, 384, 2304, 0, 0, true));
        assert!(!tiled(129, 31, 2304, 0, 0, true)); // narrow outputs (the sinks) keep it too
        assert!(tiled(129, 32, 2304, 0, 0, true));
        assert!(!tiled(129, 32, 2304, 2, 0, true)); // each base alone off 16-byte alignment falls back
        assert!(!tiled(129, 32, 2304, 0, 2, true));
        assert!(!tiled(129, 32, 2305, 0, 0, true));
        assert!(!tiled(31, 16, 2304, 0, 0, false)); // fp32 as before: 32 rows, c % 128
        assert!(!tiled(32, 16, 2304, 2, 2, false)); // misaligned fp32 bases fall back: uint4 tile loads need 16 bytes
    }

    /// Port-added: mix, mixRoles, topk and conv host checks refuse bad
    /// widths, role counts, router sizes and grids before any launch.
    #[test]
    fn glue_host_checks_refuse_bad_widths_roles_router_and_conv_grids() {
        let mut m = MixArgs {
            c: 256,
            rows: 8,
            ..MixArgs::default()
        };
        check_mix(&m).unwrap();
        assert!(!mix_uses_rows(m.rows));
        m.c = 129;
        assert_eq!(Err(Error::Inkling2MixWidth), check_mix(&m));
        m.c = 10 * 512 + 128;
        assert_eq!(Err(Error::Inkling2MixWidth), check_mix(&m));
        m.c = 256;
        m.rows = 17;
        assert!(mix_uses_rows(m.rows));
        let wide = MixArgs {
            rows: 17,
            c: 256,
            ..MixArgs::default()
        };
        check_mix_roles(&[m, wide]).unwrap();
        assert!(!mix_roles_batched(&[m, wide]));
        assert!(mix_roles_batched(&[MixArgs {
            rows: 8,
            c: 256,
            ..MixArgs::default()
        }]));
        assert_eq!(Err(Error::Inkling2MixRoles), check_mix_roles(&[]));
        assert_eq!(
            Err(Error::Inkling2MixRoles),
            check_mix_roles(&[MixArgs::default(); 4])
        );

        check_topk(4096, 32).unwrap();
        assert_eq!(Err(Error::Inkling2RouterShape), check_topk(4097, 1));
        assert_eq!(Err(Error::Inkling2RouterShape), check_topk(8, 33));

        let c = ConvArgs {
            c: 2304,
            rows: 65,
            ..ConvArgs::default()
        };
        assert_eq!(conv_grid(&c, 3), Ok([18, 3, 3]));
        assert_eq!(
            Err(Error::Inkling2ConvShape),
            conv_grid(&ConvArgs::default(), 1)
        );
        let p = rowdot_plan(129, 384, 2304, 0, 0, true, false).unwrap();
        assert_eq!(p.path, RowdotPath::Tiles);
        assert_eq!(p.groups, [5, 24, 1]);
        assert_eq!(p.threads, 256);
        let p = rowdot_plan(8, 2048, 4096, 0, 0, false, true).unwrap();
        assert_eq!(p.path, RowdotPath::Stream);
        assert_eq!(p.threads, 128);
    }
}
