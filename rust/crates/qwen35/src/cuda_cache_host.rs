//! Host-only parts of Qwen3.5's CUDA cache state: kept-row deferral,
//! diagnostic page tests, paged-cache shared-prefix detection and pending
//! head sizing.
//!
//! Host slice of `zig/src/families/qwen3_5/cuda_cache.zig` (lines 14-24,
//! 37-111) left unported by `cuda_native_plan.rs` and `cuda_reuse.rs`:
//! `keepLate`, `headBytes`, `anyShares`/`firstPage`, `pageTest`,
//! `parsePageTestValue`, `parsePageTest` and their four inline walks. The
//! existing `cuda_native_plan` helpers (`validPageTokens`, `cacheRows`,
//! `pageExtra`) are re-used and re-exported; device buffers, the `Cache`
//! arena, paged gathers and kernel joins stay device-bound.

use std::sync::OnceLock;

use tensorfold_core::environment_read;

use crate::cuda_mtp_memory::{PEND_CAP, TAP_WINDOW_ROWS};
use crate::cuda_reuse::Cache;
use crate::cuda_sm110::{DK, Geometry};

pub use crate::cuda_native_plan::{cache_rows, page_extra, valid_page_tokens};

/// Rows a drafter's tap ring holds behind a forward
/// (`cuda_cache.zig:14  pub const tap_window`).
pub const TAP_WINDOW: usize = TAP_WINDOW_ROWS;

/// Kept rows a cache may hold pending
/// (`cuda_cache.zig:17  pub const pend_cap`).
pub const PEND_CAP_ROWS: usize = PEND_CAP;

/// Pending count at which a recorded slot scan writes the state back
/// (`cuda_cache.zig:18  pub const pend_commit`).
pub const PEND_COMMIT: usize = 24;

static KEEP_LATE: OnceLock<bool> = OnceLock::new();

/// `TF_QWEN_KEEP_LATE=1` defers a keep's rows to the next slot scan
/// (`cuda_cache.zig:21  pub fn keepLate`): read once, a bad value is false.
#[must_use]
pub fn keep_late() -> bool {
    *KEEP_LATE
        .get_or_init(|| environment_read::read::<bool>("TF_QWEN_KEEP_LATE", false).unwrap_or(false))
}

/// Injected-text form of [`keep_late`] for host walks (the same
/// environment rule and fallback to false).
#[must_use]
pub fn keep_late_text(raw: Option<&str>) -> bool {
    environment_read::value::<bool>("TF_QWEN_KEEP_LATE", raw, false).unwrap_or(false)
}

/// One kept row's decay, write and key in one linear layer
/// (`cuda_cache.zig:32  pub fn headBytes`).
#[must_use]
pub fn head_bytes(g: &Geometry) -> usize {
    g.v_heads * 4 + g.v_heads * DK * 4 + g.k_heads * DK * 2
}

/// Why a diagnostic page size was refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PageTestError {
    InvalidEnvironment,
    BadQwenPageTest,
}

impl std::fmt::Display for PageTestError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            PageTestError::InvalidEnvironment => "InvalidEnvironment",
            PageTestError::BadQwenPageTest => "BadQwenPageTest",
        })
    }
}

impl std::error::Error for PageTestError {}

/// `TF_QWEN_KV_PAGE_TEST=n`: zero disables the diagnostic page table, any
/// other value must be a valid page size (`cuda_cache.zig:75  pub fn pageTest`).
///
/// # Errors
/// [`PageTestError::InvalidEnvironment`] for unreadable environment text or
/// [`PageTestError::BadQwenPageTest`] for a size outside `1..=i32::MAX`.
pub fn page_test() -> Result<usize, PageTestError> {
    let n = environment_read::read::<u64>("TF_QWEN_KV_PAGE_TEST", 0)
        .map_err(|_| PageTestError::InvalidEnvironment)?;
    if n == 0 {
        return Ok(0);
    }
    let n = usize::try_from(n).map_err(|_| PageTestError::BadQwenPageTest)?;
    parse_page_test_value(n)
}

/// Upstream `parsePageTestValue` (`cuda_cache.zig:80`).
///
/// # Errors
/// [`PageTestError::BadQwenPageTest`] outside `1..=i32::MAX`.
pub fn parse_page_test_value(n: usize) -> Result<usize, PageTestError> {
    if !valid_page_tokens(n) {
        return Err(PageTestError::BadQwenPageTest);
    }
    Ok(n)
}

/// Upstream `parsePageTest` (`cuda_cache.zig:85`): decimal text then
/// [`parse_page_test_value`].
///
/// # Errors
/// [`PageTestError::BadQwenPageTest`] for non-decimal or out-of-range text.
pub fn parse_page_test(v: &str) -> Result<usize, PageTestError> {
    let n = v
        .parse::<usize>()
        .map_err(|_| PageTestError::BadQwenPageTest)?;
    parse_page_test_value(n)
}

/// Whether two of the forward's parts' paged caches start on one KV page
/// (`cuda_cache.zig:46  pub fn anyShares`): the join kernels.
#[must_use]
pub fn any_shares(parts: &[&Cache]) -> bool {
    for (i, p) in parts.iter().enumerate() {
        if let Some(f) = first_page(p) {
            for q in &parts[..i] {
                if let Some(g) = first_page(q)
                    && f == g
                {
                    return true;
                }
            }
        }
    }
    false
}

/// A cache's first paged KV page, or none when contiguous
/// (`cuda_cache.zig:51  fn firstPage`).
#[must_use]
pub fn first_page(c: &Cache) -> Option<u32> {
    let p = c.paged.as_ref()?;
    p.ids.first().copied()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cuda_host::DeviceBuffer;
    use crate::cuda_native_plan::{PlanError, pend_bytes};
    use crate::cuda_reuse::Paged;
    use tensorfold_core::environment_read;

    /// Mirrors `cuda_cache.zig:423` "TF_QWEN_KEEP_LATE and
    /// TF_QWEN_KV_PAGE_TEST: the platform parses unset, valid and malformed
    /// text".
    #[test]
    fn keep_late_and_kv_page_test_parse_unset_valid_and_malformed_text() {
        assert_eq!(Ok(None), environment_read::parse("TF_QWEN_KEEP_LATE", None));
        assert_eq!(
            Ok(Some(1)),
            environment_read::parse("TF_QWEN_KEEP_LATE", Some("1"))
        );
        assert!(environment_read::parse("TF_QWEN_KEEP_LATE", Some("on")).is_err());
        assert_eq!(
            Ok(Some(512)),
            environment_read::parse("TF_QWEN_KV_PAGE_TEST", Some("512"))
        );
        assert!(environment_read::parse("TF_QWEN_KV_PAGE_TEST", Some("0")).is_err());
        // injected forms of keepLate's read catch a malformed value as false
        assert!(!keep_late_text(None));
        assert!(keep_late_text(Some("1")));
        assert!(!keep_late_text(Some("0")));
        assert!(!keep_late_text(Some("on")));
    }

    /// Mirrors `cuda_cache.zig:431` "KV page dimensions: diagnostic rows fit
    /// the signed kernel argument".
    #[test]
    fn kv_page_test_rows_fit_the_signed_kernel_argument() {
        assert_eq!(parse_page_test("48"), Ok(48));
        for bad in ["0", "2147483648", "18446744073709551615"] {
            assert_eq!(
                parse_page_test(bad),
                Err(PageTestError::BadQwenPageTest),
                "{bad}"
            );
        }
        assert_eq!(parse_page_test_value(1), Ok(1));
        assert_eq!(
            parse_page_test_value(i32::MAX as usize + 1),
            Err(PageTestError::BadQwenPageTest)
        );
    }

    /// Mirrors `cuda_cache.zig:438` "KV page dimensions: diagnostic admission
    /// includes its padded rows and device table".
    #[test]
    fn kv_page_test_admission_includes_padded_rows_and_device_table() {
        let g = Geometry {
            hidden: 256,
            intermediate: 256,
            layers: 2,
            vocab: 8,
            k_heads: 1,
            v_heads: 1,
            q_heads: 1,
            kv_heads: 1,
            eps: 1e-6,
            tied: true,
            context: 64,
            linear: [false; 128],
            ..Geometry::default()
        };
        assert_eq!(cache_rows(65, 48), Ok(96));
        for fp8 in [false, true] {
            assert_eq!(page_extra(&g, 65, 48, fp8), Ok(31 * g.kv_bytes(1, fp8) + 8));
        }
        assert_eq!(
            cache_rows(i32::MAX as usize, 48),
            Err(PlanError::BadQwenPageTest)
        );
        assert_eq!(cache_rows(usize::MAX, 48), Err(PlanError::BadQwenPageTest));
    }

    /// Mirrors `cuda_cache.zig:446` "Qwen share faults: a forward joins only
    /// when two parts' paged caches start on one page".
    #[test]
    fn a_forward_joins_only_when_two_paged_caches_start_on_one_page() {
        fn cache(pages: Option<Vec<u32>>) -> Cache {
            Cache {
                cap: 16,
                len: 0,
                last: None,
                pend: 0,
                delta: 0,
                paged: pages.map(|ids| Paged {
                    base: 0,
                    table: DeviceBuffer::default(),
                    ids,
                    tokens: 16,
                    own_ids: false,
                }),
                state: DeviceBuffer::default(),
                kv: DeviceBuffer::default(),
            }
        }
        let cs = [
            cache(Some(vec![4, 5])),
            cache(Some(vec![4, 9])),
            cache(Some(vec![7, 5])),
            cache(None),
        ];
        let all = [&cs[0], &cs[1], &cs[2], &cs[3]];
        assert!(any_shares(&all));
        assert!(any_shares(&all[..2]));
        // a later page in common, no table, or the first page's holder alone
        assert!(!any_shares(&all[1..]));
        assert!(!any_shares(&all[..1]));
        assert!(!any_shares(&[all[0], all[2], all[3]]));
        assert_eq!(first_page(&cs[0]), Some(4));
        assert_eq!(first_page(&cs[3]), None);
        let empty = cache(Some(Vec::new()));
        assert_eq!(first_page(&empty), None);
        assert!(!any_shares(&[&empty, &empty]));
    }

    /// Port-added: `headBytes` matches the inline head expression in
    /// `cuda_native_plan::pend_bytes`, and the deferred constants follow the
    /// upstream widths.
    #[test]
    fn head_bytes_matches_pending_sizing_and_cache_constants() {
        let g = Geometry {
            hidden: 256,
            intermediate: 256,
            layers: 2,
            vocab: 8,
            k_heads: 1,
            v_heads: 2,
            q_heads: 1,
            kv_heads: 1,
            linear: [true; 128],
            ..Geometry::default()
        };
        let head = g.v_heads * 4 + g.v_heads * DK * 4 + g.k_heads * DK * 2;
        assert_eq!(head_bytes(&g), head);
        assert_eq!(g.deltas(), 2);
        assert_eq!(pend_bytes(&g), PEND_CAP_ROWS * g.deltas() * head);
        assert_eq!((TAP_WINDOW, PEND_CAP_ROWS, PEND_COMMIT), (2048, 48, 24));
        assert_eq!(parse_page_test("2147483647"), Ok(i32::MAX as usize));
    }
}
