//! Qwen CUDA attention host selectors: the all-rows opt-in, page detection
//! and the fp8 decode tile/layout choices.
//!
//! Port of `zig/src/families/qwen3_5/cuda_attention.zig` (42 host lines; the
//! `cuda_shapes.Shape` key walk is device-side and not ported here).

use tensorfold_core::environment_read;

/// The all-rows flag's name (`cuda_attention.zig:5`).
pub const ALL_ROWS_NAME: &str = "TF_QWEN35_ATTN_ALL_ROWS";

/// The shape fields the fp8 selector reads.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AttentionShape {
    pub paged: bool,
    pub mt2: bool,
    pub w2: bool,
    pub join: bool,
}

/// The selector's function handles (upstream's anonymous `fns` struct).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fns<T> {
    pub w2whole: T,
    pub mt2_paged: T,
    pub mt2_whole: T,
    pub join: T,
    pub paged: T,
    pub whole: T,
}

/// Parse `TF_QWEN35_ATTN_ALL_ROWS` (strict: unset/blank/0 false, 1 true).
///
/// Upstream: `cuda_attention.zig:9  pub fn parseAllRows`.
///
/// # Errors
/// [`tensorfold_core::environment::Error`] for any other text.
pub fn parse_all_rows(raw: Option<&str>) -> Result<bool, tensorfold_core::environment::Error> {
    environment_read::value::<bool>(ALL_ROWS_NAME, raw, false)
}

/// Read the process's all-rows flag.
///
/// Upstream: `cuda_attention.zig:13  pub fn allRows`.
///
/// # Errors
/// [`tensorfold_core::environment::Error`] for a malformed value.
pub fn all_rows() -> Result<bool, tensorfold_core::environment::Error> {
    environment_read::read::<bool>(ALL_ROWS_NAME, false)
}

/// Only a BF16 decode window wider than one row takes the single
/// all-length rows launch.
///
/// Upstream: `cuda_attention.zig:16  pub fn rowsOnly`.
#[must_use]
pub fn rows_only(enabled: bool, prompt: bool, total: usize) -> bool {
    enabled && !prompt && total > 1
}

/// Whether any segment in the table has pages (`pt != 0`).
///
/// Upstream: `cuda_attention.zig:20  pub fn hasPages`.
#[must_use]
pub fn has_pages<T: Copy>(segs: &[T], pt: impl Fn(T) -> u64) -> bool {
    segs.iter().any(|&sg| pt(sg) != 0)
}

/// An fp8 decode window's partials kernel: the paged one reads each stream
/// through its own layout.
///
/// Upstream: `cuda_attention.zig:26  pub fn partial8`.
#[must_use]
pub fn partial8<T: Copy>(shape: AttentionShape, paged: T, whole: T) -> T {
    if shape.paged { paged } else { whole }
}

/// An fp8 decode window's rows tile: w2, MT2 (paged or whole), the join, or
/// the four-tile kernel (paged or whole).
///
/// Upstream: `cuda_attention.zig:31  pub fn rows8`.
#[must_use]
pub fn rows8<T: Copy>(shape: AttentionShape, fns: Fns<T>) -> T {
    if shape.w2 {
        fns.w2whole
    } else if shape.mt2 {
        if shape.paged {
            fns.mt2_paged
        } else {
            fns.mt2_whole
        }
    } else if shape.join {
        fns.join
    } else if shape.paged {
        fns.paged
    } else {
        fns.whole
    }
}

/// The rows a rows-tile block takes (MT2: two m16 tiles of `group` query
/// heads, else four).
///
/// Upstream: `cuda_attention.zig:36  pub fn tileRows`.
#[must_use]
pub fn tile_rows(shape: AttentionShape, group: usize) -> usize {
    if shape.mt2 {
        32 / group
    } else {
        64 / group
    }
}

/// The rows8 kernel's thread count.
///
/// Upstream: `cuda_attention.zig:40  pub fn rows8Threads`.
#[must_use]
pub fn rows8_threads(shape: AttentionShape) -> usize {
    if shape.mt2 || shape.w2 { 128 } else { 256 }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `cuda_attention.zig:44  test "Qwen attention path: fp8 decode kernels, tiles and threads by shape"`.
    #[test]
    fn fp8_decode_kernels_tiles_and_threads_by_shape() {
        let s0 = AttentionShape::default();
        let paged = AttentionShape {
            paged: true,
            ..s0
        };
        let mt2 = AttentionShape {
            mt2: true,
            ..s0
        };
        let w2 = AttentionShape {
            w2: true,
            ..s0
        };
        let fns = Fns {
            w2whole: 1,
            mt2_paged: 2,
            mt2_whole: 3,
            join: 4,
            paged: 5,
            whole: 6,
        };
        assert_eq!(
            2,
            rows8(
                AttentionShape {
                    paged: true,
                    mt2: true,
                    ..s0
                },
                fns
            )
        );
        assert_eq!(3, rows8(mt2, fns));
        assert_eq!(1, rows8(w2, fns));
        assert_eq!(
            4,
            rows8(
                AttentionShape {
                    paged: true,
                    join: true,
                    ..s0
                },
                fns
            )
        );
        assert_eq!(5, rows8(paged, fns));
        assert_eq!(6, rows8(s0, fns));
        assert_eq!(7, partial8(paged, 7, 8));
        assert_eq!(8, partial8(s0, 7, 8));
        assert_eq!(5, tile_rows(mt2, 6));
        assert_eq!(10, tile_rows(w2, 6));
        assert_eq!(128, rows8_threads(mt2));
        assert_eq!(128, rows8_threads(w2));
        assert_eq!(256, rows8_threads(paged));
    }

    /// Mirrors `cuda_attention.zig:62  test "Qwen attention path: unpaged, paged and mixed segment tables"`.
    #[test]
    fn unpaged_paged_and_mixed_segment_tables() {
        let pt = |x: (u64,)| x.0;
        assert!(!has_pages::<(u64,)>(&[], pt));
        assert!(!has_pages(&[(0,), (0,)], pt));
        assert!(has_pages(&[(0x4000,), (0,)], pt));
        assert!(has_pages(&[(0,), (0x4000,)], pt));
    }

    /// Mirrors `cuda_attention.zig:71  test "Qwen attention path: all-rows flag is strict and defaults off"`.
    #[test]
    fn all_rows_flag_is_strict_and_defaults_off() {
        for raw in [None, Some(""), Some(" "), Some("\t"), Some(" \t\r\n")] {
            assert_eq!(Ok(false), parse_all_rows(raw));
        }
        assert_eq!(Ok(false), parse_all_rows(Some("0")));
        assert_eq!(Ok(true), parse_all_rows(Some("1")));
        for raw in ["2", "yes", "on", "true", "00", "1 "] {
            assert!(parse_all_rows(Some(raw)).is_err(), "{raw}");
        }
    }

    /// Mirrors `cuda_attention.zig:78  test "Qwen attention path: all-rows opt-in is limited to multi-row decode windows"`.
    #[test]
    fn all_rows_opt_in_is_limited_to_multi_row_decode_windows() {
        for prompt in [false, true] {
            for total in [1usize, 4, 8, 16] {
                assert!(!rows_only(false, prompt, total));
                assert_eq!(!prompt && total > 1, rows_only(true, prompt, total));
            }
        }
    }
}
