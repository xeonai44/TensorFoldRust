//! Rebuild only an idle startup pool through the family's allocator, after the
//! existing warm-up has completed.
//!
//! Port of `zig/src/native/cuda_pool_after_warmup.zig` (87 lines): the pure
//! page sizing and startup line. The device probe, calibration and pool
//! attachment need a live CUDA driver and are not ported here.

use tensorfold_core::cuda_pool_sizing::CudaPoolSizing;

use crate::cuda_memory::Pool;

/// Why an idle-pool rebuild or sizing was refused (upstream's error set).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PoolWarmupError {
    /// The page geometry cannot hold the current pool's pages.
    InvalidPoolGeometry,
    /// The measured pool cannot keep its reserve under the configured limit.
    PoolReserveUnavailable,
    /// Descriptors are borrowed or pages are leased, promised or retained.
    PoolInUse,
    /// The loaded family has no page pool to replace.
    MissingPagePool,
}

impl std::fmt::Display for PoolWarmupError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            PoolWarmupError::InvalidPoolGeometry => "InvalidPoolGeometry",
            PoolWarmupError::PoolReserveUnavailable => "PoolReserveUnavailable",
            PoolWarmupError::PoolInUse => "PoolInUse",
            PoolWarmupError::MissingPagePool => "MissingPagePool",
        })
    }
}

impl std::error::Error for PoolWarmupError {}

/// Current pages stay resident at the probe: only whole pages of additional
/// measured room can be added.
///
/// Upstream: `cuda_pool_after_warmup.zig:13  pub fn size`.
///
/// # Errors
/// [`PoolWarmupError::InvalidPoolGeometry`] when `page_bytes` is zero or
/// `useful < current`; [`PoolWarmupError::PoolReserveUnavailable`] when the
/// measured pool is under its reserve or past its limit.
pub fn size(
    current: usize,
    useful: usize,
    page_bytes: u64,
    measured: Pool,
    allocated: u64,
) -> Result<usize, PoolWarmupError> {
    if page_bytes == 0 || useful < current {
        return Err(PoolWarmupError::InvalidPoolGeometry);
    }
    if measured.free < measured.reserve {
        return Err(PoolWarmupError::PoolReserveUnavailable);
    }
    if let Some(limit) = measured.limit {
        if allocated > limit {
            return Err(PoolWarmupError::PoolReserveUnavailable);
        }
    }
    let add = (measured.room(allocated) / page_bytes).min((useful - current) as u64);
    Ok(current + usize::try_from(add).unwrap_or(usize::MAX - current))
}

/// The startup line's pool-after-warm-up note; empty for no report.
///
/// Upstream: `cuda_pool_after_warmup.zig:71  pub fn text`.
#[must_use]
pub fn text(report: Option<&CudaPoolSizing>) -> String {
    let Some(s) = report else {
        return String::new();
    };
    let gib: f64 = (1u64 << 30) as f64;
    format!(
        "; pool after warm-up: estimated-plan free {:.2} GiB before allocation, measured free {:.2} GiB with initial pool resident, reserve {:.2} GiB, pages {} -> {}",
        s.estimated_free_bytes as f64 / gib,
        s.measured_free_bytes as f64 / gib,
        s.reserve_bytes as f64 / gib,
        s.estimated_pages,
        s.measured_pages,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensorfold_core::kv_pool::{self, Layout};

    fn pool(free: u64) -> Pool {
        Pool {
            free,
            total: 4096,
            reserve: 64,
            limit: None,
            unified: false,
            parked: 0,
        }
    }

    /// Upstream: `cuda_pool_after_warmup_test.zig` "CUDA pool after warmup:
    /// measured room grows an estimated plan or keeps it, in whole pages within
    /// its window".
    #[test]
    fn measured_room_grows_an_estimated_plan_or_keeps_it_in_whole_pages_within_its_window() {
        let l = Layout {
            fixed_bytes: 0,
            token_bytes: 1,
            page_tokens: 64,
            snap_bytes: 0,
            ..Layout::default()
        };
        let estimated = pool(320);
        let old = kv_pool::plan(
            &l,
            &kv_pool::Budget {
                room: estimated.room(0),
                engine: 0,
                lanes: 3,
                fixed: true,
                window: 128,
                engine_paged: true,
                ..kv_pool::Budget::default()
            },
        )
        .unwrap();
        assert_eq!(old.pages, 4);
        let useful = 3 * l.pages(128);
        for (free, expected) in [(64u64, 4usize), (127, 4), (128, 5), (192, 6), (4096, 6)] {
            let measured = pool(free);
            let pages = size(old.pages, useful, l.page_bytes(), measured, 0).unwrap();
            assert_eq!(pages, expected, "free {free}");
            assert!(pages >= old.pages);
            assert!(free - (pages - old.pages) as u64 * l.page_bytes() >= measured.reserve);
        }
    }

    /// Upstream: `cuda_pool_after_warmup_test.zig` "CUDA pool after warmup:
    /// configured limit, reserve loss and geometry never silently shrink or
    /// overspend".
    #[test]
    fn configured_limit_reserve_loss_and_geometry_never_silently_shrink_or_overspend() {
        let mut p = pool(4096);
        p.limit = Some(1064);
        assert_eq!(size(2, 8, 64, p, 1000), Ok(3));
        p.limit = Some(1000);
        assert_eq!(size(2, 8, 64, p, 1000), Ok(2));
        assert_eq!(
            size(2, 8, 64, p, 1001),
            Err(PoolWarmupError::PoolReserveUnavailable)
        );
        assert_eq!(
            size(2, 8, 64, pool(63), 0),
            Err(PoolWarmupError::PoolReserveUnavailable)
        );
        assert_eq!(
            size(2, 1, 64, pool(200), 0),
            Err(PoolWarmupError::InvalidPoolGeometry)
        );
        assert_eq!(
            size(2, 8, 0, pool(200), 0),
            Err(PoolWarmupError::InvalidPoolGeometry)
        );
        assert_eq!(
            size(usize::MAX - 1, usize::MAX, 1, pool(u64::MAX), 0),
            Ok(usize::MAX)
        );
    }

    /// Upstream: `cuda_pool_after_warmup_test.zig` "CUDA pool after warmup:
    /// strict default-off switch has exactly one counted dense CUDA row" (the
    /// registered row half; the empty report's text).
    #[test]
    fn the_switch_is_a_counted_dense_cuda_row_and_an_absent_report_prints_nothing() {
        use tensorfold_core::environment_read;
        use tensorfold_core::profile::{self, Switch};
        assert!(!environment_read::value::<bool>("TF_CUDA_POOL_AFTER_WARMUP", None, false).unwrap());
        assert!(!environment_read::value::<bool>("TF_CUDA_POOL_AFTER_WARMUP", Some("0"), false).unwrap());
        assert!(environment_read::value::<bool>("TF_CUDA_POOL_AFTER_WARMUP", Some("1"), false).unwrap());
        for raw in ["", " ", "true", "on", "01", "2", "-1"] {
            assert!(environment_read::value::<bool>("TF_CUDA_POOL_AFTER_WARMUP", Some(raw), false).is_err());
        }
        let mut count = 0;
        // Every reviewed row with this switch name: the profile carries one row
        // per switch, and it applies to dense Qwen CUDA only.
        let rows = [
            profile::entry(Switch::TfCudaPoolAfterWarmup),
        ];
        for row in rows {
            if row.name() == "TF_CUDA_POOL_AFTER_WARMUP" {
                count += 1;
                assert!(row.applies("qwen3_5", "cuda") && !row.applies("qwen3_5_moe", "cuda"));
                assert!(!row.applies("qwen3_5", "metal"));
                assert!(row.differs("1") && !row.differs("0"));
            }
        }
        assert_eq!(count, 1);
        assert_eq!(text(None), "");
    }

    /// Upstream: `cuda_pool_after_warmup_test.zig` "CUDA pool after warmup:
    /// startup explains both allocation phases and the selected capacity".
    #[test]
    fn startup_explains_both_allocation_phases_and_the_selected_capacity() {
        let line = text(Some(&CudaPoolSizing {
            estimated_free_bytes: 2 << 30,
            measured_free_bytes: 1 << 30,
            final_free_bytes: 1 << 29,
            reserve_bytes: 1 << 29,
            growth_room_bytes: 1 << 29,
            estimated_pages: 2,
            measured_pages: 4,
            page_bytes: 64,
            page_tokens: 128,
        }));
        assert!(line.contains("estimated-plan free 2.00 GiB before allocation"));
        assert!(line.contains("measured free 1.00 GiB with initial pool resident"));
        assert!(line.contains("reserve 0.50 GiB, pages 2 -> 4"));
    }
}
