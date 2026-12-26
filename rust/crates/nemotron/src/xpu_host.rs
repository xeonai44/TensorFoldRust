//! Nemotron-H XPU host planning: checkpoint format admission, timing
//! median, window buckets and the decode options.
//!
//! Port of the host surface of `zig/src/families/nemotron/xpu_model.zig`,
//! `xpu_engine.zig` and `xpu_win.zig`. The Level Zero runtime, kernels and
//! buffers stay device-bound gaps.

/// Upstream split-K attention chunk (xpu_model.zig:17 `attn_chunk`).
pub const ATTN_CHUNK: u32 = 512;
/// Split-K scratch holds at least this many chunks (xpu_model.zig:18
/// `min_chunks`).
pub const MIN_CHUNKS: u32 = 64;
/// Longest context (xpu_model.zig:19 `max_ctx`).
pub const MAX_CTX: u32 = 1 << 20;
/// Argmax partials (xpu_model.zig:20 `argmax_parts`).
pub const ARGMAX_PARTS: u32 = 64;
/// Experts a routed row takes (xpu_model.zig:21 `top_k`).
pub const TOP_K: u32 = 6;
/// Row capacity of a window (xpu_win.zig:21 `max_rows`).
pub const MAX_ROWS: u32 = 16;
/// Default rows of the next window (xpu_win.zig:19 `default_rows`).
pub const DEFAULT_ROWS: u32 = 16;
/// Prompt rows a `nem_prow.cl` sub-group holds (xpu_win.zig:24 `p_rows`).
pub const P_ROWS: u32 = 8;

/// Why an XPU checkpoint is refused (xpu_model.zig:24).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FormatError {
    UnsupportedFormat,
}

impl std::fmt::Display for FormatError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            FormatError::UnsupportedFormat => "UnsupportedFormat",
        })
    }
}

impl std::error::Error for FormatError {}

/// Rejects checkpoint tensor names the kernels do not read (NVFP4 experts,
/// FP8 Mamba projections) (xpu_model.zig:24 `checkFormat`).
///
/// # Errors
/// [`FormatError::UnsupportedFormat`] when a name carries an NVFP4 or FP8
/// scale suffix.
pub fn check_format<'a>(names: impl IntoIterator<Item = &'a str>) -> Result<(), FormatError> {
    for name in names {
        if name.ends_with(".weight_scale_2") || name.ends_with(".input_scale") {
            return Err(FormatError::UnsupportedFormat);
        }
    }
    Ok(())
}

/// The median of `v`: sorted ascending, the middle element (xpu_engine.zig:30
/// `median`).
#[must_use]
pub fn median(v: &mut [f64]) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).expect("finite timings"));
    v[v.len() / 2]
}

/// The row bucket for a window of `n` rows: 1, 2, 4, 8 or 16 at most
/// (xpu_win.zig:365 `bucket`).
#[must_use]
pub fn row_bucket(n: u32) -> usize {
    if n <= 1 {
        0
    } else if n <= 2 {
        1
    } else if n <= 4 {
        2
    } else if n <= 8 {
        3
    } else {
        4
    }
}

/// Engine decode options (xpu_engine.zig:14 `Options`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Options {
    pub context: usize,
    pub progress: bool,
    pub window_rows: u32,
    pub mtp: bool,
}

impl Default for Options {
    fn default() -> Self {
        Options {
            context: 4096,
            progress: false,
            window_rows: 0,
            mtp: false,
        }
    }
}

/// Why a window call is refused (xpu_win.zig:326 `forward`'s error set).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WindowError {
    Invalid,
    ContextFull,
    TokenOutsideVocabulary,
}

impl std::fmt::Display for WindowError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            WindowError::Invalid => "Invalid",
            WindowError::ContextFull => "ContextFull",
            WindowError::TokenOutsideVocabulary => "TokenOutsideVocabulary",
        })
    }
}

impl std::error::Error for WindowError {}

/// The argument checks of a window forward (xpu_win.zig:326): rows 1..=rcap,
/// head rows within rows, context left, prompt chunks only in place and with
/// one head row. `tokens`: the row count and whether any token is outside
/// the vocabulary.
///
/// # Errors
/// Each of the three refusals named.
pub fn check_window(
    n: u32,
    rcap: u32,
    head_rows: u32,
    pos: u32,
    cap: u32,
    inplace: bool,
) -> Result<(), WindowError> {
    if n == 0 || n > rcap || head_rows > n {
        return Err(WindowError::Invalid);
    }
    if pos.checked_add(n).is_none_or(|end| end > cap) {
        return Err(WindowError::ContextFull);
    }
    if n > MAX_ROWS && (!inplace || head_rows > 1) {
        return Err(WindowError::Invalid);
    }
    Ok(())
}

/// Whether every token is inside the vocabulary (xpu_win.zig:319
/// `uploadIds`).
///
/// # Errors
/// [`WindowError::TokenOutsideVocabulary`] for the first token at or past
/// `vocab`.
pub fn check_tokens(tokens: &[u32], vocab: u32) -> Result<(), WindowError> {
    if tokens.iter().any(|&t| t >= vocab) {
        return Err(WindowError::TokenOutsideVocabulary);
    }
    Ok(())
}

/// The thresholded top-k row count a routed MoE bucket covers (xpu_win.zig:21
/// `top_k`).
#[must_use]
pub fn window_top_k() -> u32 {
    TOP_K
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Port-added: format admission refuses NVFP4/FP8 scale suffixes and
    /// admits plain MLX 4-bit names.
    #[test]
    fn port_added_format_admission_refuses_nvfp4_and_fp8_scale_suffixes() {
        assert_eq!(
            Ok(()),
            check_format([
                "backbone.layers.0.mixer.experts.0.up_proj.weight",
                "backbone.layers.0.mixer.experts.0.up_proj.scales",
            ])
        );
        assert_eq!(
            Err(FormatError::UnsupportedFormat),
            check_format(["backbone.layers.0.mixer.in_proj.weight_scale_2"])
        );
        assert_eq!(
            Err(FormatError::UnsupportedFormat),
            check_format(["backbone.layers.0.mixer.in_proj.input_scale"])
        );
    }

    /// Port-added: the median sorts and takes the middle element; buckets
    /// follow the row ranges.
    #[test]
    fn port_added_median_buckets_and_window_checks() {
        assert_eq!(2.0, median(&mut [3.0, 1.0, 2.0]));
        assert_eq!(3.0, median(&mut [4.0, 3.0, 1.0, 2.0]));
        assert_eq!(0, row_bucket(1));
        assert_eq!(1, row_bucket(2));
        assert_eq!(2, row_bucket(4));
        assert_eq!(3, row_bucket(8));
        assert_eq!(4, row_bucket(16));
        assert_eq!(4, row_bucket(32));
        assert_eq!(Err(WindowError::Invalid), check_window(0, 16, 0, 0, 64, true));
        assert_eq!(Ok(()), check_window(16, 16, 1, 0, 64, true));
        assert_eq!(
            Err(WindowError::ContextFull),
            check_window(16, 16, 1, 50, 64, true)
        );
        assert_eq!(Ok(()), check_window(32, 64, 1, 0, 64, true));
        assert_eq!(
            Err(WindowError::Invalid),
            check_window(32, 64, 1, 0, 64, false)
        );
        assert_eq!(
            Err(WindowError::TokenOutsideVocabulary),
            check_tokens(&[0, 1, 16], 16)
        );
        assert_eq!(Ok(()), check_tokens(&[0, 15], 16));
        assert_eq!(Options { context: 4096, progress: false, window_rows: 0, mtp: false }, Options::default());
        assert_eq!(6, window_top_k());
    }
}
