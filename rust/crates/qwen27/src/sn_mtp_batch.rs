//! Multi-stream batched absorb, head pick and chain-step admission for
//! SenseNova MTP.
//!
//! Host subset of `zig/src/families/qwen27/sn_mtp_batch.zig`: `canBatch`
//! (`:15-30`). `run` (`:32`) drives Metal staging, encoders and shared
//! attention plans and stays a device-bound gap.

use crate::sn_mtp_scratch::{AbsorbItem, BATCH_STREAMS, HoldItem};

/// The attention planner's row cap (`attention_plan.zig:38 max_rows`).
pub const PLANNING_MAX_ROWS: u32 = 128;

/// Whether a set of absorb/hold items can share one batched pass.
///
/// Upstream: `sn_mtp_batch.zig:15  pub fn canBatch` (`m.abs_rows` is the
/// `abs_rows` argument and `attn.planning.max_rows` is
/// [`PLANNING_MAX_ROWS`]).
#[must_use]
pub fn can_batch(absorbs: &[AbsorbItem<'_>], holds: &[HoldItem], abs_rows: u32) -> bool {
    if absorbs.is_empty() && holds.is_empty() {
        return false;
    }
    if absorbs.len() > BATCH_STREAMS as usize || holds.len() > BATCH_STREAMS as usize {
        return false;
    }
    let row_cap = abs_rows.min(PLANNING_MAX_ROWS) as usize;
    let mut total_rows = 0usize;
    for (i, ab) in absorbs.iter().enumerate() {
        if ab.prompt_only || ab.follow.is_empty() {
            return false;
        }
        total_rows += ab.follow.len();
        for prev in &absorbs[..i] {
            if prev.stream == ab.stream {
                return false;
            }
        }
    }
    if total_rows > row_cap {
        return false;
    }
    for (i, hit) in holds.iter().enumerate() {
        for prev in &holds[..i] {
            if prev.stream == hit.stream {
                return false;
            }
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sn_mtp_scratch::Features;

    fn absorb<'a>(stream: usize, follow: &'a [u32]) -> AbsorbItem<'a> {
        AbsorbItem {
            stream,
            features: Features {
                buffer: 0,
                offset: 0,
                rows: 1,
                row_bytes: 1,
                host: false,
            },
            start: 0,
            follow,
            rows: None,
            propose: true,
            prompt_only: false,
        }
    }

    fn hold(stream: usize, depth: u32) -> HoldItem {
        HoldItem {
            stream,
            pending: 1,
            position: 0,
            depth,
        }
    }

    /// Port-added (`sn_mtp_batch.zig` has no inline walks): empty, prompt-only
    /// and empty-follow items refuse, duplicate streams refuse, and the row
    /// cap is the smaller of abs_rows and the planner's 128 (`:15-30`).
    #[test]
    fn can_batch_checks_streams_rows_and_cap() {
        let follow = [1u32, 2, 3];
        assert!(!can_batch(&[], &[], 512));
        assert!(can_batch(&[absorb(1, &follow)], &[], 512));
        assert!(can_batch(&[], &[hold(2, 1)], 512));
        assert!(can_batch(&[absorb(1, &follow)], &[hold(2, 1)], 512));
        let mut prompt_only = absorb(1, &follow);
        prompt_only.prompt_only = true;
        assert!(!can_batch(&[prompt_only], &[], 512));
        assert!(!can_batch(&[absorb(1, &[])], &[], 512));
        assert!(!can_batch(
            &[absorb(1, &follow), absorb(1, &follow)],
            &[],
            512
        ));
        assert!(!can_batch(
            &[absorb(1, &follow)],
            &[hold(2, 1), hold(2, 2)],
            512
        ));
        assert!(can_batch(
            &[absorb(1, &follow)],
            &[hold(3, 1), hold(4, 2)],
            512
        ));
        // row cap: explicit abs_rows when smaller
        assert!(!can_batch(&[absorb(1, &follow)], &[], 2));
        assert!(can_batch(&[absorb(1, &follow)], &[], 3));
        // planner max_rows 128 caps a larger abs_rows
        let rows_128 = vec![7u32; 128];
        let rows_129 = vec![7u32; 129];
        assert!(can_batch(&[absorb(0, &rows_128)], &[], 4096));
        assert!(!can_batch(&[absorb(0, &rows_129)], &[], 4096));
    }

    /// Port-added: at most 16 absorbs and 16 holds may share a batch
    /// (`batch_streams`, `sn_mtp_scratch.zig:14`).
    #[test]
    fn can_batch_caps_the_stream_count_at_sixteen() {
        let one = [1u32];
        let absorbs: Vec<AbsorbItem<'_>> = (0..16).map(|i| absorb(i, &one)).collect();
        assert!(can_batch(&absorbs, &[], 64));
        let mut seventeen = absorbs.clone();
        seventeen.push(absorb(16, &one));
        assert!(!can_batch(&seventeen, &[], 64));
        let holds16: Vec<HoldItem> = (0..16).map(|i| hold(i, 1)).collect();
        assert!(can_batch(&[], &holds16, 64));
        let mut holds17 = holds16.clone();
        holds17.push(hold(16, 1));
        assert!(!can_batch(&[], &holds17, 64));
        assert_eq!(16, BATCH_STREAMS);
        assert_eq!(128, PLANNING_MAX_ROWS);
    }
}
