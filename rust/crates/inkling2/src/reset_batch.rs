//! Opt-in reset batching arguments; strides are elements and never change
//! chunking.
//!
//! Port of `zig/src/families/inkling2/metal/reset_batch.zig` (29 lines).

/// The model's hidden width.
///
/// Upstream: `reset_batch.zig:4  pub const hidden`.
pub const HIDDEN: u32 = 2304;

/// The block slots a row's source strides over.
///
/// Upstream: `reset_batch.zig:5  pub const block_slots`.
pub const BLOCK_SLOTS: u32 = 4;

/// The most rows one batch takes.
///
/// Upstream: `reset_batch.zig:6  pub const max_rows`.
pub const MAX_ROWS: usize = 1024;

/// One reset copy's arguments, in elements: they never change chunking.
///
/// Upstream: `reset_batch.zig:8  pub const CopyArgs`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CopyArgs {
    pub count: u32,
    pub width: u32,
    pub src_stride: u32,
    pub dst_stride: u32,
}

/// The copy arguments for `rows` rows.
///
/// Upstream: `reset_batch.zig:9  pub fn copyArgs`.
///
/// # Panics
/// When `rows` is zero or past [`MAX_ROWS`]. Upstream asserts in debug; the
/// port keeps the check in every profile.
pub fn copy_args(rows: usize) -> CopyArgs {
    assert!(rows > 0 && rows <= MAX_ROWS, "rows out of range: {rows}");
    CopyArgs {
        count: (rows * HIDDEN as usize) as u32,
        width: HIDDEN,
        src_stride: BLOCK_SLOTS * HIDDEN,
        dst_stride: HIDDEN,
    }
}

/// The cached attention-residual strides for a batch.
///
/// Upstream: `reset_batch.zig:14  pub const CachedARRows`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CachedARRows {
    pub rows: u32,
    pub blocks_stride: u32,
    pub partial_stride: u32,
    pub inv_stride: u32,
    pub out_stride: u32,
    pub role_stride: u32,
}

impl Default for CachedARRows {
    /// Upstream's field defaults: one row, zero strides but the role's hidden.
    fn default() -> CachedARRows {
        CachedARRows {
            rows: 1,
            blocks_stride: 0,
            partial_stride: 0,
            inv_stride: 0,
            out_stride: 0,
            role_stride: HIDDEN,
        }
    }
}

/// The output offset of a query's row: the role stride times the query index
/// plus the row's output stride.
///
/// Upstream: `reset_batch.zig:22  pub fn outputOffset`.
///
/// # Panics
/// When `query` is past the third role or `row` past the batch's rows.
pub fn output_offset(a: CachedARRows, query: usize, row: usize) -> usize {
    assert!(
        query < 3 && row < a.rows as usize,
        "offset out of range: query {query} of 3, row {row} of {}",
        a.rows
    );
    query * a.role_stride as usize + row * a.out_stride as usize
}

/// The cached attention-residual strides for `rows` rows.
///
/// Upstream: `reset_batch.zig:26  pub fn cachedArRows`.
///
/// # Panics
/// When `rows` is zero or past [`MAX_ROWS`].
pub fn cached_ar_rows(rows: usize) -> CachedARRows {
    assert!(rows > 0 && rows <= MAX_ROWS, "rows out of range: {rows}");
    CachedARRows {
        rows: rows as u32,
        blocks_stride: BLOCK_SLOTS * HIDDEN,
        partial_stride: HIDDEN,
        inv_stride: BLOCK_SLOTS,
        out_stride: HIDDEN,
        role_stride: (rows * HIDDEN as usize) as u32,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream has no walk; the port pins the copy arguments, the cached
    /// strides, the default, and the offsets they produce.
    #[test]
    fn the_batch_arguments_are_element_strides() {
        assert_eq!(
            copy_args(1),
            CopyArgs {
                count: HIDDEN,
                width: HIDDEN,
                src_stride: BLOCK_SLOTS * HIDDEN,
                dst_stride: HIDDEN,
            }
        );
        assert_eq!(copy_args(MAX_ROWS).count, MAX_ROWS as u32 * HIDDEN);

        assert_eq!(
            cached_ar_rows(2),
            CachedARRows {
                rows: 2,
                blocks_stride: BLOCK_SLOTS * HIDDEN,
                partial_stride: HIDDEN,
                inv_stride: BLOCK_SLOTS,
                out_stride: HIDDEN,
                role_stride: 2 * HIDDEN,
            }
        );
        assert_eq!(
            CachedARRows::default(),
            CachedARRows {
                rows: 1,
                blocks_stride: 0,
                partial_stride: 0,
                inv_stride: 0,
                out_stride: 0,
                role_stride: HIDDEN,
            }
        );

        let a = cached_ar_rows(2);
        assert_eq!(output_offset(a, 0, 0), 0);
        assert_eq!(
            output_offset(a, 2, 1),
            2 * 2 * HIDDEN as usize + HIDDEN as usize
        );
    }

    #[test]
    #[should_panic(expected = "rows out of range: 0")]
    fn zero_rows_refuse() {
        copy_args(0);
    }

    #[test]
    #[should_panic(expected = "rows out of range: 1025")]
    fn rows_past_the_maximum_refuse() {
        cached_ar_rows(MAX_ROWS + 1);
    }

    #[test]
    #[should_panic(expected = "offset out of range")]
    fn a_query_past_the_third_role_refuses() {
        output_offset(cached_ar_rows(1), 3, 0);
    }
}
