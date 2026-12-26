//! Host admission checks of the headless partial prompt pass
//! (TF_QWEN27_PARTIAL_TAP).
//!
//! Port of the pure admission half of `zig/src/families/qwen27/partial_tap.zig`
//! (107 lines): layer bounds, cache-position agreement and the accepted
//! chain. The Metal tap pass (runner, GDN/attention hooks, tap unstack)
//! stays a device gap.

use crate::round_plan::Round;

/// Why the partial tap pass refused (partial_tap.zig:16-19's error names).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Error {
    RoundNotReady,
    InvalidLayerTap,
    CachePositionDiffers,
    NotAcceptedChain,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::RoundNotReady => "RoundNotReady",
            Error::InvalidLayerTap => "InvalidLayerTap",
            Error::CachePositionDiffers => "CachePositionDiffers",
            Error::NotAcceptedChain => "NotAcceptedChain",
        })
    }
}

impl std::error::Error for Error {}

/// Admission for `advancePartialTap` (partial_tap.zig:16-31).
///
/// # Errors
/// Each admission refusal named.
#[allow(clippy::too_many_arguments)] // upstream's admission signature (partial_tap.zig:16)
pub fn check_round(
    failed: bool,
    active: bool,
    frame_capacity: usize,
    layer_lex: usize,
    layer_sem: usize,
    layers: usize,
    round: &Round,
    ready: u32,
    offsets: &[u32],
) -> Result<(), Error> {
    if failed || active || round.ids.len() > frame_capacity {
        return Err(Error::RoundNotReady);
    }
    if layer_lex >= layer_sem || layer_sem + 1 >= layers {
        return Err(Error::InvalidLayerTap);
    }
    for (&slot, window) in round.slots.iter().zip(round.windows.iter()) {
        if slot >= ready || offsets.get(slot as usize) != Some(&window.start) {
            return Err(Error::CachePositionDiffers);
        }
    }
    for window in &round.windows {
        for (row, &parent) in window.parents.iter().enumerate() {
            let want = if row == 0 { -1 } else { row as i32 - 1 };
            if parent != want {
                return Err(Error::NotAcceptedChain);
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::round_plan::{Input, Round};

    fn round() -> Round {
        let ids = [1u32, 2, 3];
        Round::init(
            &[Input {
                slot: 0,
                start: 5,
                capacity: 64,
                ids: &ids,
                parents: None,
            }],
            4,
            2,
            100,
        )
        .unwrap()
    }

    /// Port-added: check_round follows partial_tap.zig:16's admission order.
    #[test]
    fn port_added_partial_tap_admission() {
        let r = round();
        assert_eq!(Ok(()), check_round(false, false, 128, 20, 40, 64, &r, 1, &[5]));
        assert_eq!(
            Err(Error::RoundNotReady),
            check_round(true, false, 128, 20, 40, 64, &r, 1, &[5])
        );
        assert_eq!(
            Err(Error::RoundNotReady),
            check_round(false, false, 2, 20, 40, 64, &r, 1, &[5])
        );
        assert_eq!(
            Err(Error::InvalidLayerTap),
            check_round(false, false, 128, 40, 40, 64, &r, 1, &[5])
        );
        assert_eq!(
            Err(Error::InvalidLayerTap),
            check_round(false, false, 128, 20, 63, 64, &r, 1, &[5])
        );
        assert_eq!(
            Err(Error::CachePositionDiffers),
            check_round(false, false, 128, 20, 40, 64, &r, 0, &[5])
        );
        assert_eq!(
            Err(Error::CachePositionDiffers),
            check_round(false, false, 128, 20, 40, 64, &r, 1, &[4])
        );
        let mut tree = round();
        tree.windows[0].parents[2] = 0;
        assert_eq!(
            Err(Error::NotAcceptedChain),
            check_round(false, false, 128, 20, 40, 64, &tree, 1, &[5])
        );
    }
}
