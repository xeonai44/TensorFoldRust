//! Opt-in mapped-host KV pages; recurrent state and verify runs stay on the
//! device.
//!
//! Port of `zig/src/families/qwen3_5/cuda_kv_host.zig` (45 lines): the
//! host-only cap arithmetic, device/shared checks, mode switch and refusal
//! messages. `room` is not ported here because it reads `cuda_pages.layout`
//! over the engine's memory layout (the unported CUDA pages/engine host path);
//! the inline test file's host assertions (`cuda_kv_host_test.zig:92-104`) are
//! mirrored, while the device `Storage`/`Pages` walks wait on the CUDA paging
//! device seam.
//!
//! Labelled adaptations: Zig's `anyerror` refusals are [`Error`] with the
//! upstream names; the `l`/`o` `anytype` options become explicit pure
//! functions (`bytes`, `check_device`, `check_shared`, `refusal`) taking the
//! already-read values. `on_host` reads the registered `TF_QWEN_KV_HOST`
//! profile switch (upstream `profile.get(.TF_QWEN_KV_HOST) == "1"`).

use tensorfold_core::profile::{self, Switch};

/// The module's named refusals (upstream's inferred error set).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    QwenKvHostNeedsPages,
    QwenKvHostCap,
    QwenKvHostNeedsPagedEngine,
    QwenKvHostIntegrated,
    QwenKvHostShare,
    Overflow,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::QwenKvHostNeedsPages => "QwenKvHostNeedsPages",
            Error::QwenKvHostCap => "QwenKvHostCap",
            Error::QwenKvHostNeedsPagedEngine => "QwenKvHostNeedsPagedEngine",
            Error::QwenKvHostIntegrated => "QwenKvHostIntegrated",
            Error::QwenKvHostShare => "QwenKvHostShare",
            Error::Overflow => "Overflow",
        })
    }
}

impl std::error::Error for Error {}

/// Whether mapped-host KV pages are enabled (`TF_QWEN_KV_HOST == "1"`),
/// reading the registered profile switch.
///
/// Upstream: `cuda_kv_host.zig:5  pub fn onHost`.
#[must_use]
pub fn on_host() -> bool {
    profile::get(Switch::TfQwenKvHost).is_some_and(|v| v == "1")
}

/// Pure text form of [`on_host`] (upstream checks `std.mem.eql(u8, v, "1")`).
#[must_use]
pub fn on_host_text(raw: Option<&str>) -> bool {
    raw == Some("1")
}

/// A whole window of KV pages, never state runs or unused host placeholders
/// for them.
///
/// Upstream: `cuda_kv_host.zig:16  pub fn bytes`.
///
/// # Errors
/// [`Error::QwenKvHostNeedsPages`] for zero tokens/page bytes,
/// [`Error::Overflow`] on the checked ceil/multiply, [`Error::QwenKvHostCap`]
/// when the cap is below the whole window.
pub fn bytes(rows: usize, tokens: usize, page_bytes: u64, cap: Option<u64>) -> Result<u64, Error> {
    if tokens == 0 || page_bytes == 0 {
        return Err(Error::QwenKvHostNeedsPages);
    }
    let n = (rows as u64).div_ceil(tokens as u64);
    let total = n.checked_mul(page_bytes).ok_or(Error::Overflow)?;
    if let Some(limit) = cap {
        if limit < total {
            return Err(Error::QwenKvHostCap);
        }
    }
    Ok(total)
}

/// Upstream: `cuda_kv_host.zig:26  pub fn checkDevice`.
///
/// # Errors
/// [`Error::QwenKvHostNeedsPages`] for zero pages,
/// [`Error::QwenKvHostNeedsPagedEngine`] unless `all`,
/// [`Error::QwenKvHostIntegrated`] on an integrated GPU.
pub fn check_device(integrated: bool, pages: usize, all: bool) -> Result<(), Error> {
    if pages == 0 {
        return Err(Error::QwenKvHostNeedsPages);
    }
    if !all {
        return Err(Error::QwenKvHostNeedsPagedEngine);
    }
    if integrated {
        return Err(Error::QwenKvHostIntegrated);
    }
    Ok(())
}

/// Upstream: `cuda_kv_host.zig:33  pub fn checkShared`.
///
/// # Errors
/// [`Error::QwenKvHostShare`] when any shared snapshot is present.
pub fn check_shared(snaps: usize) -> Result<(), Error> {
    if snaps > 0 {
        return Err(Error::QwenKvHostShare);
    }
    Ok(())
}

/// The serving options `refusal` inspects.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RefusalOptions {
    pub lanes: usize,
    pub spill: bool,
    pub learn: bool,
    pub learn_conversations: bool,
}

/// Host capacity mode admits one stream and no disk-backed prompt snapshots.
///
/// Upstream: `cuda_kv_host.zig:37  pub fn refusal`.
#[must_use]
pub fn refusal(enabled: bool, o: &RefusalOptions) -> Option<&'static str> {
    if !enabled {
        return None;
    }
    if o.lanes != 1 {
        return Some("TF_QWEN_KV_HOST supports one stream: set --parallel 1");
    }
    if o.spill {
        return Some("TF_QWEN_KV_HOST cannot use --spill-gib; serve without spill");
    }
    if o.learn || o.learn_conversations {
        return Some(
            "TF_QWEN_KV_HOST cannot use disk snapshots; serve without --learn or --learn-conversations",
        );
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors the host assertions of `cuda_kv_host_test.zig:92-104`
    /// ("kv safety: Qwen host KV cap includes lookahead but no run pages and
    /// refuses unsupported geometry").
    #[test]
    fn host_kv_cap_includes_lookahead_and_refuses_unsupported_geometry() {
        assert_eq!(bytes(129, 16, 56, None), Ok(504));
        assert_eq!(bytes(129, 16, 56, Some(503)), Err(Error::QwenKvHostCap));
        assert_eq!(bytes(129, 16, 56, Some(504)), Ok(504));
        assert_eq!(bytes(128, 0, 56, None), Err(Error::QwenKvHostNeedsPages));
        assert_eq!(bytes(129, 16, u64::MAX, None), Err(Error::Overflow));
        assert_eq!(check_device(false, 0, false), Err(Error::QwenKvHostNeedsPages));
        assert_eq!(
            check_device(false, 16, false),
            Err(Error::QwenKvHostNeedsPagedEngine)
        );
        assert_eq!(check_device(true, 16, true), Err(Error::QwenKvHostIntegrated));
        assert_eq!(check_device(false, 16, true), Ok(()));
        assert_eq!(check_shared(0), Ok(()));
        assert_eq!(check_shared(1), Err(Error::QwenKvHostShare));
    }

    /// Port-added: the mode switch is the literal `"1"` and the refusal order
    /// is lanes, spill, then learn/learn_conversations.
    #[test]
    fn host_mode_switch_and_refusal_order() {
        assert!(on_host_text(Some("1")));
        assert!(!on_host_text(Some("true")));
        assert!(!on_host_text(Some("0")));
        assert!(!on_host_text(None));
        let ok = RefusalOptions { lanes: 1, ..RefusalOptions::default() };
        assert_eq!(refusal(false, &RefusalOptions { lanes: 8, spill: true, ..ok }), None);
        assert_eq!(
            refusal(true, &RefusalOptions { lanes: 2, spill: true, learn: true, learn_conversations: true }),
            Some("TF_QWEN_KV_HOST supports one stream: set --parallel 1")
        );
        assert_eq!(
            refusal(true, &RefusalOptions { lanes: 1, spill: true, learn: true, ..ok }),
            Some("TF_QWEN_KV_HOST cannot use --spill-gib; serve without spill")
        );
        assert_eq!(
            refusal(true, &RefusalOptions { lanes: 1, spill: false, learn: true, ..ok }),
            Some("TF_QWEN_KV_HOST cannot use disk snapshots; serve without --learn or --learn-conversations")
        );
        assert_eq!(
            refusal(true, &RefusalOptions { lanes: 1, spill: false, learn: false, learn_conversations: true }),
            Some("TF_QWEN_KV_HOST cannot use disk snapshots; serve without --learn or --learn-conversations")
        );
        assert_eq!(refusal(true, &ok), None);
    }
}
