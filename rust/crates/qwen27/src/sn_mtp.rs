//! Host arithmetic of the SenseNova single-layer MTP drafter (`sn_mtp.zig`):
//! stream KV bytes, draft depth clamping and absorb-position admission.
//!
//! Port of the host-testable formulas of `zig/src/families/qwen27/sn_mtp.zig`
//! (593 lines). `Mtp`'s Metal attention/ops/scratch, `available` (checkpoint
//! `mtp.safetensors` presence), `absorb`/`hold`/`draftRound` launches and
//! `encodeTransformer` stay device gaps; the scratch layout and item records
//! already live in `sn_mtp_scratch`.

use crate::config::Config;
use crate::sn_mtp_scratch::{BATCH_CAP, MAX_DEPTH};

/// The drafter's stream KV and speculative chain bytes per token
/// (`sn_mtp.zig:61  kvSlotBytes`).
///
/// Upstream: `sn_mtp.zig:61  pub fn kvSlotBytes`.
#[must_use]
pub fn kv_slot_bytes(c: &Config, capacity: usize) -> usize {
    slot_bytes(c.kv_dim(), capacity, c.hidden)
}

/// The same bytes from explicit dimensions (`sn_mtp.zig:65  slotBytes`).
///
/// Upstream: `sn_mtp.zig:65  pub fn slotBytes`.
#[must_use]
pub fn slot_bytes(kv_dim: usize, capacity: usize, hidden: usize) -> usize {
    2 * kv_dim * capacity * 2
        + MAX_DEPTH as usize * 16
        + (MAX_DEPTH as usize + 1) * hidden * 2
}

/// TF_MTP_DRAFTS clamped to 1..=max_depth (`sn_mtp.zig:181`).
///
/// Upstream: `sn_mtp.zig:181` (`std.math.clamp(env, 1, max_depth)`).
#[must_use]
pub fn clamped_depth(requested: u32) -> u32 {
    requested.clamp(1, MAX_DEPTH)
}

/// The prompt rows of a batch capacity the drafter allocates scratch for:
/// `promptRows(min(batch_cap, capacity))` with the default shared-prefix chain
/// geometry, whose prompt limit is the frame's 2048 rows (`sn_mtp.zig:104`,
/// `attention_plan.zig:61`).
///
/// Upstream: `sn_mtp.zig:104` (`eff_batch`).
#[must_use]
pub fn effective_batch(capacity: usize) -> u32 {
    BATCH_CAP.min(capacity as u32)
}

/// Why an absorb item refused (`sn_mtp.zig:286-295`'s error names).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AbsorbError {
    BadMtpAbsorb,
    BadMtpFeatures,
    BadMtpPosition,
    BadMtpStream,
    DuplicateMtpStream,
    NoFreeMtpSlot,
    UnknownMtpStream,
    MissingSenseNovaMtpPrereqs,
}

impl std::fmt::Display for AbsorbError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            AbsorbError::BadMtpAbsorb => "BadMtpAbsorb",
            AbsorbError::BadMtpFeatures => "BadMtpFeatures",
            AbsorbError::BadMtpPosition => "BadMtpPosition",
            AbsorbError::BadMtpStream => "BadMtpStream",
            AbsorbError::DuplicateMtpStream => "DuplicateMtpStream",
            AbsorbError::NoFreeMtpSlot => "NoFreeMtpSlot",
            AbsorbError::UnknownMtpStream => "UnknownMtpStream",
            AbsorbError::MissingSenseNovaMtpPrereqs => "MissingSenseNovaMtpPrereqs",
        })
    }
}

impl std::error::Error for AbsorbError {}

/// The stream's context after one absorb's admission
/// (`sn_mtp.zig:286-292`): first items at a non-zero start seed `begin` and
/// `len`; the start must equal `len`, the feature row must be `hidden * 2`
/// bytes, and the kept span must fit `capacity`.
///
/// # Errors
/// Each refusal upstream raises in the same order.
#[allow(clippy::too_many_arguments)] // upstream's absorb admission inputs (sn_mtp.zig:286)
pub fn admit_absorb(
    stream: usize,
    begin: u64,
    len: u64,
    start: u64,
    total: usize,
    row_bytes: u32,
    hidden: usize,
    capacity: usize,
    selected_rows: Option<usize>,
) -> Result<(u64, u64), AbsorbError> {
    if stream == 0 {
        return Err(AbsorbError::BadMtpStream);
    }
    if let Some(sel) = selected_rows {
        if sel != total {
            return Err(AbsorbError::BadMtpAbsorb);
        }
    }
    if row_bytes as usize != hidden * 2 {
        return Err(AbsorbError::BadMtpFeatures);
    }
    let (begin, len) = if len == 0 && start > 0 {
        (start, start)
    } else {
        (begin, len)
    };
    if start != len || start.saturating_sub(begin).saturating_add(total as u64) > capacity as u64 {
        return Err(AbsorbError::BadMtpPosition);
    }
    Ok((begin, len))
}

/// Stream slot lookup: stream 0 has no slot, one stream owns at most one
/// slot, and the first free slot is reused (`sn_mtp.zig:248-285`).
///
/// # Errors
/// `BadMtpStream` for stream 0, `DuplicateMtpStream` when open, and
/// `UnknownMtpStream` when no slot owns it.
pub fn stream_slot(
    slots: &[Option<usize>],
    stream: usize,
    open: bool,
) -> Result<Option<usize>, AbsorbError> {
    if stream == 0 {
        return Err(AbsorbError::BadMtpStream);
    }
    if open {
        if slots.contains(&Some(stream)) {
            return Err(AbsorbError::DuplicateMtpStream);
        }
        return Ok(slots.iter().position(Option::is_none));
    }
    slots
        .iter()
        .position(|s| *s == Some(stream))
        .map(Some)
        .ok_or(AbsorbError::UnknownMtpStream)
}

/// The held drafts check (`sn_mtp.zig:452  held`): output longer than held
/// refuses.
///
/// # Errors
/// `TooFewMtpDrafts` is outside this enum's upstream slice; upstream's held
/// errors are `UnknownMtpStream`/`TooFewMtpDrafts`; the port carries only the
/// stream lookup and compares lengths at the call site.
#[must_use]
pub fn held_depths_match(out_len: usize, held_count: usize) -> bool {
    out_len <= held_count
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Port-added: sn_mtp.zig:61-65 slot bytes and :181 depth clamp.
    #[test]
    fn port_added_slot_bytes_and_depth_clamp() {
        let c = Config::default();
        let kv = c.kv_dim();
        let cap = 4096usize;
        assert_eq!(
            2 * kv * cap * 2 + 4 * 16 + 5 * c.hidden * 2,
            kv_slot_bytes(&c, cap)
        );
        assert_eq!(kv_slot_bytes(&c, cap), slot_bytes(kv, cap, c.hidden));
        assert_eq!(1, clamped_depth(0));
        assert_eq!(1, clamped_depth(1));
        assert_eq!(3, clamped_depth(3));
        assert_eq!(4, clamped_depth(9));
        assert_eq!(128, effective_batch(128));
        assert_eq!(2048, effective_batch(2048));
        assert_eq!(2048, effective_batch(4096));
    }

    /// Port-added: sn_mtp.zig:286 absorb admission and :248 stream slots.
    #[test]
    fn port_added_absorb_admission_and_stream_slots() {
        assert_eq!(
            Err(AbsorbError::BadMtpStream),
            admit_absorb(0, 0, 0, 0, 1, 8, 4, 16, None)
        );
        assert_eq!(
            Err(AbsorbError::BadMtpAbsorb),
            admit_absorb(2, 0, 0, 0, 3, 8, 4, 16, Some(2))
        );
        assert_eq!(
            Err(AbsorbError::BadMtpFeatures),
            admit_absorb(2, 0, 0, 0, 3, 9, 4, 16, None)
        );
        // first non-zero start seeds begin = len = start
        assert_eq!(
            Ok((5, 5)),
            admit_absorb(2, 0, 0, 5, 4, 8, 4, 16, Some(4))
        );
        assert_eq!(
            Err(AbsorbError::BadMtpPosition),
            admit_absorb(2, 0, 0, 5, 20, 8, 4, 16, None)
        );
        assert_eq!(
            Err(AbsorbError::BadMtpPosition),
            admit_absorb(2, 0, 4, 0, 1, 8, 4, 16, None)
        );
        let mut slots = vec![None, Some(3), None];
        assert_eq!(Err(AbsorbError::BadMtpStream), stream_slot(&slots, 0, true));
        assert_eq!(
            Err(AbsorbError::DuplicateMtpStream),
            stream_slot(&slots, 3, true)
        );
        assert_eq!(Ok(Some(0)), stream_slot(&slots, 9, true));
        slots[0] = Some(9);
        assert_eq!(Ok(Some(2)), stream_slot(&slots, 4, true));
        assert_eq!(Ok(Some(1)), stream_slot(&slots, 3, false));
        assert_eq!(
            Err(AbsorbError::UnknownMtpStream),
            stream_slot(&slots, 4, false)
        );
        assert!(held_depths_match(2, 3));
        assert!(!held_depths_match(4, 3));
    }
}
