//! Opt-in mapped-host KV pages; recurrent state and verify runs stay on the
//! device.
//!
//! Port of `zig/src/families/qwen3_5/cuda_kv_host.zig` (45 lines): the
//! host-only cap arithmetic, device/shared checks, mode switch, refusal
//! messages and `room` over the ported `cuda_native_plan::pages_layout`
//! host sizing. The inline test file's host assertions
//! (`cuda_kv_host_test.zig:92-104`) are mirrored, while the device
//! `Storage`/`Pages` walks wait on the CUDA paging device seam.
//!
//! Labelled adaptations: Zig's `anyerror` refusals are [`Error`] with the
//! upstream names; the `l`/`o` `anytype` options become explicit pure
//! functions (`bytes`, `check_device`, `check_shared`, `refusal`) taking the
//! already-read values. `on_host` reads the registered `TF_QWEN_KV_HOST`
//! profile switch (upstream `profile.get(.TF_QWEN_KV_HOST) == "1"`).

use tensorfold_core::profile::{self, Switch};

use crate::cuda_mtp_memory::EngineSizing;

/// The module's named refusals (upstream's inferred error set).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    QwenKvHostNeedsPages,
    QwenKvHostCap,
    QwenKvHostNeedsPagedEngine,
    QwenKvHostIntegrated,
    QwenKvHostShare,
    Overflow,
    InvalidEnvironment,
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
            Error::InvalidEnvironment => "InvalidEnvironment",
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

/// The opt-in host room: only the explicit host path reads the GiB cap or
/// the model's geometry, then charges a whole window of KV pages.
///
/// Upstream: `cuda_kv_host.zig:11  pub fn room`.
///
/// Labelled adaptation: upstream's `l: anytype` (`e`, `capacity`,
/// `page_tokens`, `ringBytes()`, `extra`) is passed as explicit components
/// over the ported [`EngineSizing`] host record.
///
/// # Errors
/// [`Error::InvalidEnvironment`] for a malformed `TF_QWEN_KV_HOST_GIB`, or
/// the [`bytes`] refusals for the computed page layout.
pub fn room(
    e: &EngineSizing,
    capacity: usize,
    page_tokens: usize,
    ring_bytes: usize,
    extra: usize,
) -> Result<u64, Error> {
    let raw = tensorfold_core::environment_read::raw_text("TF_QWEN_KV_HOST_GIB");
    room_with(
        e,
        capacity,
        page_tokens,
        ring_bytes,
        extra,
        on_host(),
        raw.as_deref(),
    )
}

/// Pure form of [`room`]: `enabled` is the [`on_host`] switch and `gib_raw`
/// is the raw `TF_QWEN_KV_HOST_GIB` text.
///
/// # Errors
/// [`Error::InvalidEnvironment`] for a malformed GiB cap, or the [`bytes`]
/// refusals for the computed page layout.
pub fn room_with(
    e: &EngineSizing,
    capacity: usize,
    page_tokens: usize,
    ring_bytes: usize,
    extra: usize,
    enabled: bool,
    gib_raw: Option<&str>,
) -> Result<u64, Error> {
    if !enabled {
        return Ok(0);
    }
    let cap = tensorfold_core::environment_read::value::<u64>("TF_QWEN_KV_HOST_GIB", gib_raw, 0)
        .map_err(|_| Error::InvalidEnvironment)?;
    if page_tokens > u32::MAX as usize {
        return Err(Error::Overflow);
    }
    let layout = crate::cuda_native_plan::pages_layout(e, capacity, page_tokens, ring_bytes, extra);
    let rows = capacity
        .checked_add(crate::cuda_native_plan::WINDOW_ROWS as usize)
        .ok_or(Error::Overflow)?;
    let limit = if cap == 0 {
        None
    } else {
        Some(cap.checked_shl(30).ok_or(Error::Overflow)?)
    };
    bytes(rows, page_tokens, layout.page_bytes(), limit)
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
        assert_eq!(
            check_device(false, 0, false),
            Err(Error::QwenKvHostNeedsPages)
        );
        assert_eq!(
            check_device(false, 16, false),
            Err(Error::QwenKvHostNeedsPagedEngine)
        );
        assert_eq!(
            check_device(true, 16, true),
            Err(Error::QwenKvHostIntegrated)
        );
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
        let ok = RefusalOptions {
            lanes: 1,
            ..RefusalOptions::default()
        };
        assert_eq!(
            refusal(
                false,
                &RefusalOptions {
                    lanes: 8,
                    spill: true,
                    ..ok
                }
            ),
            None
        );
        assert_eq!(
            refusal(
                true,
                &RefusalOptions {
                    lanes: 2,
                    spill: true,
                    learn: true,
                    learn_conversations: true
                }
            ),
            Some("TF_QWEN_KV_HOST supports one stream: set --parallel 1")
        );
        assert_eq!(
            refusal(
                true,
                &RefusalOptions {
                    lanes: 1,
                    spill: true,
                    learn: true,
                    ..ok
                }
            ),
            Some("TF_QWEN_KV_HOST cannot use --spill-gib; serve without spill")
        );
        assert_eq!(
            refusal(
                true,
                &RefusalOptions {
                    lanes: 1,
                    spill: false,
                    learn: true,
                    ..ok
                }
            ),
            Some(
                "TF_QWEN_KV_HOST cannot use disk snapshots; serve without --learn or --learn-conversations"
            )
        );
        assert_eq!(
            refusal(
                true,
                &RefusalOptions {
                    lanes: 1,
                    spill: false,
                    learn: false,
                    learn_conversations: true
                }
            ),
            Some(
                "TF_QWEN_KV_HOST cannot use disk snapshots; serve without --learn or --learn-conversations"
            )
        );
        assert_eq!(refusal(true, &ok), None);
    }

    fn sizing() -> EngineSizing {
        let mut g = crate::cuda_sm110::Geometry {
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
            ..crate::cuda_sm110::Geometry::default()
        };
        g.linear[0] = true;
        EngineSizing {
            g,
            kv8: false,
            scratch_rows: crate::cuda_mtp_memory::GRID_ROWS,
            taps: [0; 8],
            n_taps: 0,
            rollback_capable: false,
        }
    }

    /// Port-added: `room` is zero when host KV is off, otherwise charges the
    /// whole page window over `cuda_native_plan::pages_layout` and applies
    /// the GiB cap (malformed cap is `InvalidEnvironment`, too small is
    /// `QwenKvHostCap`).
    #[test]
    fn room_charges_the_window_pages_and_applies_the_gib_cap() {
        let e = sizing();
        let capacity = 64;
        let tokens = 16;
        let layout = crate::cuda_native_plan::pages_layout(&e, capacity, tokens, 0, 0);
        let want = bytes(
            capacity + crate::cuda_native_plan::WINDOW_ROWS as usize,
            tokens,
            layout.page_bytes(),
            None,
        )
        .unwrap();
        assert_eq!(room_with(&e, capacity, tokens, 0, 0, false, None), Ok(0));
        assert_eq!(room_with(&e, capacity, tokens, 0, 0, true, None), Ok(want));
        assert_eq!(
            room_with(&e, capacity, tokens, 0, 0, true, Some("0")),
            Err(Error::InvalidEnvironment)
        );
        assert_eq!(
            room_with(&e, capacity, tokens, 0, 0, true, Some("1")),
            Ok(want)
        );
        assert_eq!(
            room_with(&e, capacity, tokens, 0, 0, true, Some("not-a-number")),
            Err(Error::InvalidEnvironment)
        );
        // a 2M-token window exceeds one GiB at 1024 bytes a token
        assert_eq!(
            room_with(&e, 2_000_000, tokens, 0, 0, true, Some("1")),
            Err(Error::QwenKvHostCap)
        );
    }
}
