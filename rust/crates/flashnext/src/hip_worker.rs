//! A tensor-parallel rank above 0: the host-safe message validation from
//! `zig/src/families/flashnext/hip/worker.zig` (163 lines).
//!
//! `Op`, `step` and `slot_fits` plus both upstream security tests. The
//! `follow` loop (cache leasing, forwards, snapshots over the link) is a
//! device/runtime gap.

/// A message's first word; rank 0 decides everything, a rank only applies it
/// (`worker.zig:10  pub const Op`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Op {
    Stop = 0,
    Begin = 1,
    Fill = 2,
    Verify = 3,
    Keep = 4,
    Release = 5,
    Snap = 6,
    Restore = 7,
    Drop = 8,
}

impl Op {
    /// The operation `word` names, if any (`worker.zig:15  std.enums.fromInt`).
    #[must_use]
    pub fn from_word(word: u32) -> Option<Op> {
        match word {
            0 => Some(Op::Stop),
            1 => Some(Op::Begin),
            2 => Some(Op::Fill),
            3 => Some(Op::Verify),
            4 => Some(Op::Keep),
            5 => Some(Op::Release),
            6 => Some(Op::Snap),
            7 => Some(Op::Restore),
            8 => Some(Op::Drop),
            _ => None,
        }
    }

    /// The fixed words this step reads, including its first
    /// (`worker.zig:16  const need`).
    #[must_use]
    pub fn words(self) -> usize {
        match self {
            Op::Stop => 1,
            Op::Release | Op::Drop => 2,
            Op::Begin | Op::Verify | Op::Restore => 3,
            Op::Fill | Op::Keep | Op::Snap => 4,
        }
    }
}

/// Why a message's step was refused (`worker.zig:13  error set`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StepError {
    EmptyMessage,
    ShortMessage,
    UnknownStep,
}

impl std::fmt::Display for StepError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            StepError::EmptyMessage => "EmptyMessage",
            StepError::ShortMessage => "ShortMessage",
            StepError::UnknownStep => "UnknownStep",
        })
    }
}

impl std::error::Error for StepError {}

/// A message's step once it holds every fixed word that step reads: no word
/// from the link is an index or tag before (`worker.zig:13  pub fn step`).
///
/// # Errors
/// [`StepError::EmptyMessage`], [`StepError::UnknownStep`] or
/// [`StepError::ShortMessage`].
pub fn step(w: &[u32]) -> Result<Op, StepError> {
    let Some(&first) = w.first() else {
        return Err(StepError::EmptyMessage);
    };
    let op = Op::from_word(first).ok_or(StepError::UnknownStep)?;
    if w.len() < op.words() {
        return Err(StepError::ShortMessage);
    }
    Ok(op)
}

/// A begin's cache slot: one this rank's pool holds, or the next (rank 0
/// leases the lowest slot no stream holds) (`worker.zig:27  pub fn slotFits`).
#[must_use]
pub fn slot_fits(slot: u32, slots: usize) -> bool {
    u64::from(slot) <= slots as u64
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Mirrors `worker.zig:141` test "security: a step from the link is
    /// refused unless its message holds the words it reads".
    #[test]
    fn step_refuses_messages_without_the_words_they_read() {
        assert_eq!(Err(StepError::EmptyMessage), step(&[]));
        assert_eq!(Err(StepError::UnknownStep), step(&[9]));
        assert_eq!(Err(StepError::UnknownStep), step(&[0xffff_ffff]));
        assert_eq!(Ok(Op::Stop), step(&[0]));
        let needs = [
            (Op::Release, 2),
            (Op::Drop, 2),
            (Op::Begin, 3),
            (Op::Verify, 3),
            (Op::Restore, 3),
            (Op::Fill, 4),
            (Op::Keep, 4),
            (Op::Snap, 4),
        ];
        let mut words = [0u32, 1, 2, 3];
        for (op, need) in needs {
            words[0] = op as u32;
            assert_eq!(Err(StepError::ShortMessage), step(&words[..need - 1]));
            assert_eq!(Ok(op), step(&words[..need]));
        }
    }

    /// Mirrors `worker.zig:158` test "security: a begin's cache slot is
    /// refused past this rank's pool, and the next slot passes".
    #[test]
    fn slot_fits_refuses_past_pool_and_next_slot_passes() {
        assert!(slot_fits(0, 0));
        assert!(slot_fits(7, 7));
        assert!(!slot_fits(8, 7));
        assert!(!slot_fits(0xffff_ffff, 7));
    }

    /// Port-added: every op word round-trips and unknown words stay unknown.
    #[test]
    fn op_from_word_round_trips_known_ops() {
        for op in [
            Op::Stop,
            Op::Begin,
            Op::Fill,
            Op::Verify,
            Op::Keep,
            Op::Release,
            Op::Snap,
            Op::Restore,
            Op::Drop,
        ] {
            assert_eq!(Some(op), Op::from_word(op as u32));
        }
        assert_eq!(None, Op::from_word(9));
    }
}
