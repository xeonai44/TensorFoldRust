//! `TF_QWEN_KV_SHARE`'s host settings and page-grid marks for the Qwen3.5
//! CUDA prompt cache over the pool's pages (`prompt_radix.zig`): how many
//! recurrent-state snapshots to keep, when that is too few for the parallel
//! streams, whether snapshots use device buffers, and how a plan's marks snap
//! to the page grid.
//!
//! Port of the host helpers of `zig/src/families/qwen3_5/cuda_prefix.zig`
//! (236 lines): `sharing` (`:14`), `fewSnapshots` (`:25`), `deviceSnapshots`
//! (`:70`) and `Prefix.onGrid` (`:158`), with the inline walks `:29`, `:36`,
//! `:168`, the `sharing` matrix of `cuda_request_starts_test.zig:57-77` and
//! the snapshot GPU switch use at `cuda_prefix_fault_test.zig:69-74`. The
//! `Prefix` store, `Owner`, `Snap`, its save/restore/drop copies, lease
//! adoption/swapping and CUDA snapshot fallback (`:64`–`:236` besides
//! `onGrid`) are page/session/device-bound and stay gaps.
//!
//! Labelled adaptations: process-environment mutation in the walks becomes
//! the pure text seam [`sharing_of`] (the same shape as `cuda_pages`'s
//! `paging_of`/`paging_text`); [`on_grid`] takes the page size, plan start and
//! marks directly and returns an owned `Vec`, returning empty for a zero page
//! size where upstream would trap dividing. `few_snapshots` saturates the
//! product so absurd inputs cannot overflow.

use std::fmt;

use tensorfold_core::profile::{self, Switch};

/// The snapshot-count switch (`cuda_prefix.zig:13`).
pub const SHARE_SWITCH: &str = "TF_QWEN_KV_SHARE";
/// The device-snapshot opt-in (`cuda_prefix.zig:71`).
pub const SNAPSHOT_GPU_SWITCH: &str = "TF_QWEN_KV_SNAPSHOT_GPU";

/// The sharing helpers' refusals (upstream's inferred error names).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    /// `error.BadQwenKvShare` (`cuda_prefix.zig:16`).
    BadQwenKvShare,
    /// `error.QwenRequestStartsWithSharedKv` (`cuda_prefix.zig:19`).
    QwenRequestStartsWithSharedKv,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Error::BadQwenKvShare => "BadQwenKvShare",
            Error::QwenRequestStartsWithSharedKv => "QwenRequestStartsWithSharedKv",
        })
    }
}

impl std::error::Error for Error {}

/// `TF_QWEN_KV_SHARE=n`: keep prompts as pool pages and at most `n`
/// recurrent-state snapshots (0, empty or unset: off).
///
/// Upstream: `cuda_prefix.zig:14  pub fn sharing`.
///
/// # Errors
/// [`Error::BadQwenKvShare`] for text that is not a whole count, or
/// [`Error::QwenRequestStartsWithSharedKv`] when a positive count meets
/// `TF_QWEN_REQUEST_STARTS=1`.
pub fn sharing() -> Result<usize, Error> {
    let share = profile::given(Switch::TfQwenKvShare);
    let starts = profile::lookup(crate::cuda_request_starts::SWITCH_NAME);
    sharing_of(share.as_deref(), starts.as_deref())
}

/// Text form of [`sharing`]: `profile.given`'s blank-to-unset rule for the
/// share switch and `profile.lookup`'s exact `"1"` request-starts refusal.
///
/// # Errors
/// [`Error::BadQwenKvShare`] for text that is not a whole count, or
/// [`Error::QwenRequestStartsWithSharedKv`] when a positive count meets
/// `starts == Some("1")`.
pub fn sharing_of(share: Option<&str>, starts: Option<&str>) -> Result<usize, Error> {
    let Some(v) = share else {
        return Ok(0);
    };
    if v.trim_matches([' ', '\t', '\r', '\n']).is_empty() {
        return Ok(0);
    }
    let snaps = v.parse::<usize>().map_err(|_| Error::BadQwenKvShare)?;
    if snaps > 0 && starts == Some("1") {
        return Err(Error::QwenRequestStartsWithSharedKv);
    }
    Ok(snaps)
}

/// Below 4 snapshots a stream, live streams evict each other's before a
/// resume (8 at 8 streams resumed none).
///
/// Upstream: `cuda_prefix.zig:25  pub fn fewSnapshots`.
#[must_use]
pub fn few_snapshots(snaps: usize, parallel: usize) -> bool {
    snaps > 0 && snaps < 4_usize.saturating_mul(parallel)
}

/// Whether device-backed snapshot buffers were asked for: only `"1"`.
///
/// Upstream: `cuda_prefix.zig:70  fn deviceSnapshots`.
#[must_use]
pub fn device_snapshots_of(value: Option<&str>) -> bool {
    value == Some("1")
}

/// `TF_QWEN_KV_SNAPSHOT_GPU=1`: device-backed kept recurrent state instead of
/// the pinned-host fallback.
#[must_use]
pub fn device_snapshots() -> bool {
    device_snapshots_of(profile::lookup(SNAPSHOT_GPU_SWITCH).as_deref())
}

/// The plan's page-edge marks become real cold-pass cuts, independent of the
/// compute chunk grid.
///
/// Upstream: `cuda_prefix.zig:158  fn onGrid` (it frees `plan.marks` and
/// returns an owned slice). Labelled safe default: `page_tokens == 0` returns
/// an empty plan instead of trapping on the zero remainder.
#[must_use]
pub fn on_grid(page_tokens: usize, from: u32, marks: &[u32]) -> Vec<u32> {
    if page_tokens == 0 {
        return Vec::new();
    }
    let page = page_tokens as u64;
    let mut out = Vec::new();
    for &m in marks {
        let g = (u64::from(m) - u64::from(m) % page) as u32;
        if g > from && out.last() != Some(&g) {
            out.push(g);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `cuda_prefix.zig:29  test "TF_QWEN_KV_SHARE below 4 snapshots
    /// a stream is too few; off is not"`.
    #[test]
    fn below_four_snapshots_a_stream_is_too_few_and_off_is_not() {
        assert!(few_snapshots(8, 8));
        assert!(few_snapshots(31, 8));
        assert!(!few_snapshots(32, 8));
        assert!(!few_snapshots(0, 8));
        assert!(few_snapshots(1, 1));
        assert!(few_snapshots(3, 1));
        assert!(!few_snapshots(4, 1));
        assert!(!few_snapshots(1, 0));
        assert!(!few_snapshots(usize::MAX, usize::MAX));
    }

    /// Mirrors `cuda_prefix.zig:36  test "TF_QWEN_KV_SHARE: unset, empty or
    /// whitespace-only text is off, a count keeps its meaning, other text is
    /// refused"` through the env-free [`sharing_of`] seam (starts unset).
    #[test]
    fn unset_blank_count_and_refused_share_text() {
        assert_eq!(sharing_of(None, None), Ok(0));
        for v in ["", " ", "\t", " \t\r\n"] {
            assert_eq!(sharing_of(Some(v), None), Ok(0), "{v:?}");
        }
        for (v, n) in [("0", 0), ("32", 32), ("016", 16)] {
            assert_eq!(sharing_of(Some(v), None), Ok(n), "{v:?}");
        }
        for v in ["on", " 32", "32 ", "-1"] {
            assert_eq!(
                sharing_of(Some(v), None),
                Err(Error::BadQwenKvShare),
                "{v:?}"
            );
        }
        assert_eq!(
            sharing_of(Some("99999999999999999999999999"), None),
            Err(Error::BadQwenKvShare)
        );
        // the switch is a registered profile name, and the live read is safe
        assert_eq!(
            profile::registered(SHARE_SWITCH),
            Some(Switch::TfQwenKvShare)
        );
        let _ = sharing();
        let _ = device_snapshots();
    }

    /// Mirrors the sharing matrix of `cuda_request_starts_test.zig:57-77`:
    /// request starts only refuse shared KV on the exact `"1"`, and off/zero
    /// shares ignore it.
    #[test]
    fn request_starts_refuse_only_with_positive_shared_kv() {
        assert_eq!(sharing_of(Some("32"), None), Ok(32));
        for v in [
            None,
            Some(""),
            Some("0"),
            Some("off"),
            Some("on"),
            Some("true"),
            Some("2"),
        ] {
            assert_eq!(sharing_of(Some("32"), v), Ok(32), "{v:?}");
        }
        assert_eq!(
            sharing_of(Some("32"), Some("1")),
            Err(Error::QwenRequestStartsWithSharedKv)
        );
        for v in [None, Some("0"), Some("00")] {
            assert_eq!(sharing_of(v, Some("1")), Ok(0), "{v:?}");
        }
        for v in ["1", "32", "00032"] {
            assert_eq!(
                sharing_of(Some(v), Some("1")),
                Err(Error::QwenRequestStartsWithSharedKv),
                "{v:?}"
            );
        }
        assert_eq!(
            sharing_of(Some("bad"), Some("1")),
            Err(Error::BadQwenKvShare)
        );
    }

    /// Mirrors `cuda_prefix.zig:168  test "Qwen share faults: save marks use
    /// the page grid, not the compute grid"`.
    #[test]
    fn save_marks_use_the_page_grid_not_the_compute_grid() {
        let marks = on_grid(256, 256, &[512, 768, 1024, 4096]);
        assert_eq!(marks, vec![512, 768, 1024, 4096]);
    }

    /// Port-added: duplicate grids collapse, marks at or below the plan start
    /// drop, non-grid marks floor, and the device-snapshot switch is exact.
    #[test]
    fn page_grid_dedups_drops_past_start_and_device_switch_is_exact() {
        assert_eq!(
            on_grid(256, 256, &[0, 1, 128, 255, 256, 300, 511]),
            Vec::<u32>::new()
        );
        assert_eq!(
            on_grid(256, 256, &[300, 512, 512, 600, 700, 768, 769]),
            vec![512, 768]
        );
        assert_eq!(on_grid(256, 0, &[1, 2, 256, 257, 512]), vec![256, 512]);
        assert_eq!(on_grid(0, 0, &[256, 512]), Vec::<u32>::new());
        assert_eq!(on_grid(256, u32::MAX, &[u32::MAX]), Vec::<u32>::new());
        assert!(device_snapshots_of(Some("1")));
        for v in [
            None,
            Some(""),
            Some("0"),
            Some("true"),
            Some("01"),
            Some(" 1"),
        ] {
            assert!(!device_snapshots_of(v), "{v:?}");
        }
    }
}
