//! One host-backed Qwen window, with its table and state run charged to device memory.
//!
//! Port of `zig/src/native/cuda_kv_host.zig` (21 lines).

use crate::kv_pool::{Layout, Plan};

/// Why the host-backed window cannot be planned (upstream's arithmetic error union).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    /// The layout's page multiplication overflowed `u64`.
    Overflow,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Overflow")
    }
}

impl std::error::Error for Error {}

/// Device bytes the large table and state run take: `runPages * pageBytes + fixed_bytes`.
///
/// Upstream: `cuda_kv_host.zig:19  pub fn deviceBytes`.
///
/// # Errors
/// [`Error::Overflow`] when the product or sum does not fit `u64`.
pub fn device_bytes(l: &Layout) -> Result<u64, Error> {
    let run = (l.run_pages() as u64)
        .checked_mul(l.page_bytes())
        .ok_or(Error::Overflow)?;
    run.checked_add(l.fixed_bytes).ok_or(Error::Overflow)
}

/// A one-lane host-backed window plan; `None` with `problem` set when the lane
/// count or the device room refuses.
///
/// Upstream: `cuda_kv_host.zig:5  pub fn plan`.
///
/// # Errors
/// [`Error::Overflow`] when [`device_bytes`] overflows.
pub fn plan(
    l: &Layout,
    room: u64,
    lanes: u32,
    host: u64,
    problem: &mut String,
) -> Result<Option<Plan>, Error> {
    if lanes != 1 {
        problem.push_str("TF_QWEN_KV_HOST supports one stream: set --parallel 1");
        return Ok(None);
    }
    let device = device_bytes(l)?;
    if device > room {
        *problem = format!(
            "TF_QWEN_KV_HOST needs {device} device bytes for its table and state run; the budget leaves {room}"
        );
        return Ok(None);
    }
    let pages = host / l.page_bytes();
    Ok(Some(Plan {
        lanes: 1,
        pages: usize::try_from(pages).unwrap_or(usize::MAX),
        snaps: 0,
        copied: 0,
        kept: 0,
        taken: 0,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn layout() -> Layout {
        Layout {
            fixed_bytes: 1024,
            token_bytes: 16,
            page_tokens: 4,
            snap_bytes: 0,
            run_bytes: 128,
            full_layers: 1,
            window: None,
        }
    }

    /// Port-added: the window's device charge and one-stream refusal mirror
    /// `cuda_kv_host.zig`'s contract.
    #[test]
    fn a_host_window_charges_run_pages_and_fixed_bytes_and_refuses_more_than_one_lane() {
        let l = layout();
        assert_eq!(device_bytes(&l), Ok(2 * l.page_bytes() + 1024));
        let mut problem = String::new();
        assert_eq!(plan(&l, 1024, 2, 1 << 20, &mut problem), Ok(None));
        assert_eq!(problem, "TF_QWEN_KV_HOST supports one stream: set --parallel 1");
        let mut problem = String::new();
        assert_eq!(plan(&l, 100, 1, 1 << 20, &mut problem), Ok(None));
        assert!(problem.contains("device bytes for its table and state run"));
        let mut problem = String::new();
        let p = plan(&l, 1 << 20, 1, 1024 * 1024, &mut problem).unwrap().unwrap();
        assert_eq!(p.lanes, 1);
        assert_eq!(p.pages, (1024 * 1024) / l.page_bytes() as usize);
        assert_eq!((p.snaps, p.copied), (0, 0));
    }
}
