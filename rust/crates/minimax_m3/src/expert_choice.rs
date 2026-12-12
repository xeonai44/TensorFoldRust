//! MiniMax-M3 Metal's decode expert path, independent of pipeline loading and
//! launch encoding.
//!
//! Port of `zig/src/families/minimax_m3/expert_choice.zig` (11 lines).

/// The grouped pipeline slot for `bits`, or none for indexed decode. Q8
/// requires its explicit opt-in.
///
/// Upstream: `expert_choice.zig:4  pub fn groupedExpertSlot`.
pub fn grouped_expert_slot(bits: u32, q8_opt_in: bool) -> Option<usize> {
    match bits {
        3 => Some(0),
        4 => Some(1),
        8 => q8_opt_in.then_some(2),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream has no walk; the port pins the table, Q8's opt-in, and the
    /// refusal of every other width.
    #[test]
    fn the_slot_follows_the_width_and_q8s_opt_in() {
        let cases = [
            (3, false, Some(0)),
            (4, false, Some(1)),
            (8, true, Some(2)),
            (8, false, None),
            (2, true, None),
            (5, true, None),
            (16, true, None),
        ];
        for (bits, opt_in, want) in cases {
            assert_eq!(
                grouped_expert_slot(bits, opt_in),
                want,
                "bits {bits}, opt-in {opt_in}"
            );
        }
    }
}
