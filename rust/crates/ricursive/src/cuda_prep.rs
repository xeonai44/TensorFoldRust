//! Ripple's attention prep on CUDA (ricursive_prep.cu): glue.metal's rc_prep,
//! q dense and k, v into a ring or pages.
//!
//! Port of the host admission/grid helpers of `zig/src/families/ricursive/cuda_prep.zig`
//! (`Pages`, `Rows`, `Prep`, `RepRows`, `admit`, `grid`, `admitRows`, `gridRows`).
//! Kernel launches need a CUDA stream/function and are not part of this slice.

pub const HEAD_DIM: usize = 128;
/// A warp a (head, row), 8 warps a block: tf_rc_prep's and tf_rc_prep_rows' __launch_bounds__.
const WARPS: usize = 8;
pub const THREADS: usize = 32 * WARPS;

pub const PAGES_STRIDE_DEFAULT: usize = 0;

/// A stream's pages as window_attention's paged prompt reads them.
///
/// Upstream: `cuda/window_attention.zig` `Pages`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Pages {
    pub table: u64,
    pub page_elems: usize,
    pub tokens: usize,
    pub stride: usize,
}

impl Pages {
    #[must_use]
    pub fn new(table: u64, page_elems: usize, tokens: usize) -> Pages {
        Pages {
            table,
            page_elems,
            tokens,
            stride: PAGES_STRIDE_DEFAULT,
        }
    }
}

/// A CUDA launch dimension triple.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Dim3 {
    pub x: u32,
    pub y: u32,
    pub z: u32,
}

/// One projection's bf16 output rows (ricursive_prep.cuh Rows): the first row
/// and the elements between rows.
///
/// Upstream: `cuda_prep.zig:48  pub const Rows`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rows {
    pub x: u64,
    pub stride: i32,
    pub pad: i32,
}

impl Rows {
    /// Upstream: `cuda_prep.zig:54  Rows.of`.
    #[must_use]
    pub fn of(x: u64, stride: usize) -> Rows {
        Rows {
            x,
            stride: stride as i32,
            pad: 0,
        }
    }
}

/// `rows` rows at pos + row: q, and k and v at ring slot (pos + row) % ring or
/// in pages; `rope` false: NoPE, normed.
///
/// Upstream: `cuda_prep.zig:58  pub const Prep`.
#[derive(Clone, Copy, Debug)]
pub struct Prep {
    pub xq: Rows,
    pub xk: Rows,
    pub xv: Rows,
    pub inv: u64,
    pub qw: u64,
    pub kw: u64,
    pub q: u64,
    pub kc: u64,
    pub vc: u64,
    pub rows: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub pos: usize,
    pub ring: usize,
    pub rope: bool,
    pub eps: f32,
    pub pg: Option<Pages>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrepError {
    PrepShape,
    PageShape,
    RingTooSmall,
}

impl std::fmt::Display for PrepError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for PrepError {}

impl Default for Prep {
    fn default() -> Prep {
        Prep {
            xq: Rows::of(0, 0),
            xk: Rows::of(0, 0),
            xv: Rows::of(0, 0),
            inv: 0,
            qw: 0,
            kw: 0,
            q: 0,
            kc: 0,
            vc: 0,
            rows: 0,
            heads: 0,
            kv_heads: 0,
            pos: 0,
            ring: 0,
            rope: true,
            eps: 1e-6,
            pg: None,
        }
    }
}

/// The writes the kernel takes: a ring at least the call's rows, or pages each
/// holding `tokens` whole rows.
///
/// Upstream: `cuda_prep.zig:61  pub fn admit`.
///
/// # Errors
/// [`PrepError`] naming the refusal.
pub fn admit(p: &Prep) -> Result<(), PrepError> {
    if p.pos + p.rows > i32::MAX as usize {
        return Err(PrepError::PrepShape);
    }
    if let Some(pg) = p.pg {
        if pg.tokens == 0
            || pg.tokens > i32::MAX as usize
            || pg.page_elems < pg.tokens * p.kv_heads * HEAD_DIM
            || pg.page_elems > i64::MAX as usize
        {
            return Err(PrepError::PageShape);
        }
    } else if p.rows > p.ring {
        return Err(PrepError::RingTooSmall);
    }
    Ok(())
}

/// A block of 8 heads across, a row down.
///
/// Upstream: `cuda_prep.zig:68  pub fn grid`.
#[must_use]
pub fn grid(p: &Prep) -> Dim3 {
    Dim3 {
        x: (p.heads + p.kv_heads).div_ceil(WARPS) as u32,
        y: p.rows as u32,
        z: 1,
    }
}

/// tf_rc_prep_rows: row r at pos[r] of stream slot[r] (device int32,
/// replayable); rows a ring apart must not share.
///
/// Upstream: `cuda_prep.zig:84  pub const PrepRows`.
#[derive(Clone, Copy, Debug)]
pub struct PrepRows {
    pub xq: Rows,
    pub xk: Rows,
    pub xv: Rows,
    pub inv: u64,
    pub qw: u64,
    pub kw: u64,
    pub q: u64,
    pub kc: u64,
    pub vc: u64,
    pub rows: usize,
    pub heads: usize,
    pub kv_heads: usize,
    pub pos: u64,
    pub slot: Option<u64>,
    pub ring: usize,
    pub rope: bool,
    pub eps: f32,
    pub pg: Option<Pages>,
}

impl Default for PrepRows {
    fn default() -> PrepRows {
        PrepRows {
            xq: Rows::of(0, 0),
            xk: Rows::of(0, 0),
            xv: Rows::of(0, 0),
            inv: 0,
            qw: 0,
            kw: 0,
            q: 0,
            kc: 0,
            vc: 0,
            rows: 0,
            heads: 0,
            kv_heads: 0,
            pos: 0,
            slot: None,
            ring: 0,
            rope: true,
            eps: 1e-6,
            pg: None,
        }
    }
}

/// The writes tf_rc_prep_rows takes: a ring (positions on the device,
/// unchecked), or pages of `tokens` whole rows.
///
/// Upstream: `cuda_prep.zig:87  pub fn admitRows`.
///
/// # Errors
/// [`PrepError::PageShape`] or [`PrepError::RingTooSmall`].
pub fn admit_rows(p: &PrepRows) -> Result<(), PrepError> {
    if let Some(pg) = p.pg {
        if pg.tokens == 0
            || pg.tokens > i32::MAX as usize
            || pg.page_elems < pg.tokens * p.kv_heads * HEAD_DIM
            || pg.page_elems > i64::MAX as usize
            || pg.stride > i32::MAX as usize
        {
            return Err(PrepError::PageShape);
        }
    } else if p.ring == 0 || p.ring > i32::MAX as usize {
        return Err(PrepError::RingTooSmall);
    }
    Ok(())
}

/// tf_rc_prep's grid: a block of 8 heads across, a row down.
///
/// Upstream: `cuda_prep.zig:94  pub fn gridRows`.
#[must_use]
pub fn grid_rows(p: &PrepRows) -> Dim3 {
    Dim3 {
        x: (p.heads + p.kv_heads).div_ceil(WARPS) as u32,
        y: p.rows as u32,
        z: 1,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: `cuda_prep.zig:131  test "launch geometry: 88 heads in 11 blocks a row, Rows as the kernel's struct"`.
    #[test]
    fn launch_geometry_88_heads_in_11_blocks_a_row_rows_as_the_kernels_struct() {
        let p = Prep {
            rows: 2048,
            heads: 80,
            kv_heads: 8,
            pos: 0,
            ring: 3072,
            ..Prep::default()
        };
        let g = grid(&p);
        assert_eq!(g.x, 11);
        assert_eq!(g.y, 2048);
        assert_eq!(std::mem::size_of::<Rows>(), 16);
        assert_eq!(THREADS, 256);
    }

    /// Upstream: `cuda_prep.zig:139  test "admit: a ring holds the call's rows; pages hold 512 whole rows of 8 heads"`.
    #[test]
    fn admit_a_ring_holds_the_calls_rows_pages_hold_512_whole_rows_of_8_heads() {
        let mut p = Prep {
            rows: 2048,
            heads: 80,
            kv_heads: 8,
            pos: 6000,
            ring: 3072,
            ..Prep::default()
        };
        admit(&p).unwrap();
        p.ring = 2047;
        assert_eq!(admit(&p), Err(PrepError::RingTooSmall));
        p.pg = Some(Pages::new(0, 512 * 8 * 128, 512));
        admit(&p).unwrap(); // pages: no ring
        p.pg.as_mut().unwrap().page_elems -= 1;
        assert_eq!(admit(&p), Err(PrepError::PageShape));
        p.pg = Some(Pages::new(0, 0, 0));
        assert_eq!(admit(&p), Err(PrepError::PageShape));
    }

    /// Upstream: `cuda_prep.zig:153  test "rows: tf_rc_prep's grid; a ring of some rows, or pages of whole rows and an int32 table stride"`.
    #[test]
    fn rows_tf_rc_preps_grid_a_ring_of_some_rows_or_pages_of_whole_rows_and_an_int32_table_stride() {
        let mut p = PrepRows {
            rows: 64,
            heads: 80,
            kv_heads: 8,
            pos: 0,
            ring: 3072,
            ..PrepRows::default()
        };
        let g = grid_rows(&p);
        assert_eq!(g.x, 11);
        assert_eq!(g.y, 64);
        admit_rows(&p).unwrap();
        p.rows = 4096; // several streams' rows: more than one ring holds, each in its own
        admit_rows(&p).unwrap();
        p.ring = 0;
        assert_eq!(admit_rows(&p), Err(PrepError::RingTooSmall));
        p.pg = Some(Pages {
            table: 0,
            page_elems: 512 * 8 * 128,
            tokens: 512,
            stride: 256,
        });
        admit_rows(&p).unwrap(); // pages: no ring
        p.pg.as_mut().unwrap().stride = 1 << 31;
        assert_eq!(admit_rows(&p), Err(PrepError::PageShape));
        p.pg = Some(Pages {
            table: 0,
            page_elems: 512 * 8 * 128 - 1,
            tokens: 512,
            stride: 256,
        });
        assert_eq!(admit_rows(&p), Err(PrepError::PageShape));
    }
}
