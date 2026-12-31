//! Qwen3.5's paging switches and page-count host rules (`TF_QWEN_KV_PAGES`,
//! `TF_QWEN_KV_PAGES_ALL`, `TF_QWEN_POOL_LOG`).
//!
//! Host subset of `zig/src/families/qwen3_5/cuda_pages.zig` (309 lines): the
//! environment parsers, `mostPages`/`layout` (already ported in
//! [`crate::cuda_native_plan`]) and all six inline host tests. The device
//! `Pages` arena, leases, storage and CUDA copies stay device-bound.

use tensorfold_core::kv_pool;
use tensorfold_core::profile::{self, Switch};

use crate::cuda_mtp_memory::EngineSizing;
use crate::cuda_native_plan;

/// Rows past a request's prompt and reply its pages hold: one more forward's
/// (a verify window or a prompt chunk).
/// Upstream: `cuda_pages.zig:15  pub const window_rows = engine.grid_rows`.
pub const WINDOW_ROWS: u32 = cuda_native_plan::WINDOW_ROWS;

/// TF_QWEN_KV_PAGES unset: a window each, dense or MoE, as on main.
/// Upstream: `cuda_pages.zig:18  pub const unset_pages`.
pub const UNSET_PAGES: usize = 0;

/// Why a page setting was refused (upstream `error{BadQwenKvPages}`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadQwenKvPages,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("BadQwenKvPages")
    }
}

impl std::error::Error for Error {}

/// TF_QWEN_KV_PAGES=n: n-position pages from one pool, `--parallel` a cap
/// (0, empty or unset: a window each).
/// Upstream: `cuda_pages.zig:21  pub fn paging`.
///
/// # Errors
/// [`Error::BadQwenKvPages`] for text that is not a whole number in range.
pub fn paging() -> Result<usize, Error> {
    let raw = profile::given(Switch::TfQwenKvPages);
    paging_text(raw.as_deref())
}

/// Text form of [`paging`]: `profile.given`'s blank-to-unset rule followed by
/// [`paging_of`].
///
/// Labelled adaptation: upstream's environment-mutating test feeds the same
/// text through `profile.given`; this separator keeps the test free of process
/// environment mutation.
///
/// # Errors
/// [`Error::BadQwenKvPages`] for text that is not a whole number in range.
pub fn paging_text(raw: Option<&str>) -> Result<usize, Error> {
    let v = raw.filter(|s| !s.trim_matches([' ', '\t', '\r', '\n']).is_empty());
    paging_of(v)
}

/// Upstream: `cuda_pages.zig:25  pub fn pagingOf`.
///
/// # Errors
/// [`Error::BadQwenKvPages`] for text that is not a whole number in range.
pub fn paging_of(v: Option<&str>) -> Result<usize, Error> {
    match v {
        None => Ok(UNSET_PAGES),
        Some(text) => parse_paging(text),
    }
}

/// Upstream: `cuda_pages.zig:29  pub fn parsePaging`.
///
/// # Errors
/// [`Error::BadQwenKvPages`] when the text is not a decimal `usize`, or a
/// nonzero count outside `validPageTokens`.
pub fn parse_paging(v: &str) -> Result<usize, Error> {
    let n = v.parse::<usize>().map_err(|_| Error::BadQwenKvPages)?;
    if n != 0 && !cuda_native_plan::valid_page_tokens(n) {
        return Err(Error::BadQwenKvPages);
    }
    Ok(n)
}

/// TF_QWEN_KV_PAGES_ALL=1: every stream on pages, the engine's own too.
/// Upstream: `cuda_pages.zig:36  pub fn pagedOnly`.
#[must_use]
pub fn paged_only() -> bool {
    let raw = profile::get(Switch::TfQwenKvPagesAll);
    paged_only_of(raw.as_deref())
}

/// Upstream: `cuda_pages.zig:40  pub fn pagedOnlyOf`.
#[must_use]
pub fn paged_only_of(v: Option<&str>) -> bool {
    v == Some("1")
}

/// Pages a stream maps at most: a full window and one more forward.
/// Upstream: `cuda_pages.zig:45  fn mostPages`.
#[must_use]
pub fn most_pages(capacity: usize, tokens: usize) -> usize {
    cuda_native_plan::most_pages(capacity, tokens)
}

/// A lane's table and `fixed` bytes; its keys and values a token; a run of its
/// state, log, taps and a `ring`-byte ring.
/// Upstream: `cuda_pages.zig:50  pub fn layout`.
#[must_use]
pub fn layout(
    e: &EngineSizing,
    capacity: usize,
    tokens: usize,
    ring: usize,
    fixed: usize,
) -> kv_pool::Layout {
    cuda_native_plan::pages_layout(e, capacity, tokens, ring, fixed)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `cuda_pages.zig:283` "a stream's pages: its prompt, reply and
    /// one more forward, no more than a full window's".
    #[test]
    fn a_streams_pages_are_its_prompt_reply_and_one_more_forward() {
        let l = kv_pool::Layout {
            fixed_bytes: 1,
            token_bytes: 64 << 10,
            page_tokens: 256,
            snap_bytes: 1,
            ..kv_pool::Layout::default()
        };
        assert_eq!(l.need(1, 0, u64::from(WINDOW_ROWS)), 17);
        assert_eq!(l.need(100, 29, u64::from(WINDOW_ROWS)), 17);
        assert_eq!(most_pages(32768, 256), 144);
        assert!(l.need(32768 - 1, 1, u64::from(WINDOW_ROWS)) <= most_pages(32768, 256));
    }

    /// Mirrors `cuda_pages.zig:293` "KV page dimensions: pool rows fit the
    /// signed kernel argument and zero disables paging".
    #[test]
    fn kv_page_dimensions_fit_the_signed_kernel_argument_and_zero_disables_paging() {
        assert_eq!(parse_paging("0"), Ok(0));
        assert_eq!(parse_paging("48"), Ok(48));
        assert_eq!(parse_paging("2147483648"), Err(Error::BadQwenKvPages));
        assert_eq!(
            parse_paging("18446744073709551615"),
            Err(Error::BadQwenKvPages)
        );
    }

    /// Mirrors `cuda_pages.zig:301` "Qwen pages default: unset or 0 keeps
    /// windows, a set size pages".
    #[test]
    fn qwen_pages_default_unset_or_zero_keeps_windows_a_set_size_pages() {
        assert_eq!(paging_of(None), Ok(0));
        assert_eq!(paging_of(Some("0")), Ok(0));
        assert_eq!(paging_of(Some("256")), Ok(256));
        assert_eq!(paging_of(Some("128")), Ok(128));
        assert_eq!(paging_of(Some("1")), Ok(1));
        assert_eq!(paging_of(Some("")), Err(Error::BadQwenKvPages));
    }

    /// Mirrors `cuda_pages.zig:311` "TF_QWEN_KV_PAGES: unset, empty or
    /// whitespace-only text keeps windows, a size keeps its meaning, other
    /// text is refused" via [`paging_text`] instead of process env mutation.
    #[test]
    fn tf_qwen_kv_pages_text_keeps_unset_and_blank_unset_and_refuses_other_text() {
        assert_eq!(paging_text(None), Ok(UNSET_PAGES));
        for v in ["", " ", "\t", " \t\r\n"] {
            assert_eq!(paging_text(Some(v)), Ok(UNSET_PAGES), "{v:?}");
        }
        for (v, n) in [("0", 0), ("256", 256), ("128", 128)] {
            assert_eq!(paging_text(Some(v)), Ok(n), "{v:?}");
        }
        for v in ["on", " 256", "256 ", "2147483648"] {
            assert_eq!(paging_text(Some(v)), Err(Error::BadQwenKvPages), "{v:?}");
        }
    }

    /// Mirrors `cuda_pages.zig:331` "Qwen pages default: TF_QWEN_KV_PAGES_ALL
    /// unset keeps the engine's stream a window; 1 pages it".
    #[test]
    fn qwen_pages_all_default_is_off_and_one_pages_it() {
        assert!(!paged_only_of(None));
        assert!(paged_only_of(Some("1")));
        for v in ["0", "", "true", "01", " 1 "] {
            assert!(!paged_only_of(Some(v)), "{v:?}");
        }
    }

    /// Mirrors `cuda_pages.zig:339` "TF_QWEN_POOL_LOG: the platform parses
    /// unset, valid and malformed text".
    #[test]
    fn tf_qwen_pool_log_parses_unset_valid_and_malformed_text() {
        use tensorfold_core::environment_read;
        assert_eq!(environment_read::parse("TF_QWEN_POOL_LOG", None), Ok(None));
        assert_eq!(
            environment_read::parse("TF_QWEN_POOL_LOG", Some("1")),
            Ok(Some(1))
        );
        assert!(environment_read::parse("TF_QWEN_POOL_LOG", Some("on")).is_err());
    }
}
