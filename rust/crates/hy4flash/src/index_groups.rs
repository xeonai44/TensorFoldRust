//! Logical sparse-index groups shared by CUDA and Metal; token slots define
//! group boundaries.
//!
//! Port of `families/hy4_flash/index_groups.zig` (61 lines).

/// Tokens a group holds.
pub const SLOTS: usize = 4;

/// Why a grouping is refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Overflow,
    ZeroGroupBudget,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::Overflow => "Overflow",
            Error::ZeroGroupBudget => "ZeroGroupBudget",
        })
    }
}

impl std::error::Error for Error {}

/// The pool's group and width.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PoolShape {
    pub groups: u32,
    pub width: u32,
}

/// What an append adds: the first whole group, how many closed, the pending
/// slots.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Append {
    pub first_group: usize,
    pub new_groups: usize,
    pub pending_slots: usize,
}

/// Each completed group consumes four token slots and uses the first one's
/// rotary position (index_groups.zig:18).
///
/// # Errors
/// [`Error::Overflow`] when the token count does not fit.
pub fn append(previous: usize, count: usize) -> Result<Append, Error> {
    let after = previous.checked_add(count).ok_or(Error::Overflow)?;
    Ok(Append {
        first_group: previous / SLOTS,
        new_groups: after / SLOTS - previous / SLOTS,
        pending_slots: after % SLOTS,
    })
}

/// What the sparse selector may rank.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Frontier {
    pub visible_end: usize,
    pub indexed_groups: usize,
    pub current_group_start: usize,
    pub groups_to_recall: usize,
}

/// The sparse selector ranks only closed earlier groups, always including the
/// causal part of the current group (index_groups.zig:35).
///
/// # Errors
/// [`Error::ZeroGroupBudget`] for no budget, or [`Error::Overflow`] for the
/// slot's end.
pub fn frontier(query_slot: usize, group_budget: usize) -> Result<Frontier, Error> {
    if group_budget == 0 {
        return Err(Error::ZeroGroupBudget);
    }
    let end = query_slot.checked_add(1).ok_or(Error::Overflow)?;
    let group = query_slot / SLOTS;
    Ok(Frontier {
        visible_end: end,
        indexed_groups: group,
        current_group_start: group * SLOTS,
        groups_to_recall: group.min(group_budget - 1),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream's walk: prefix continuation closes the same groups after
    /// draft rejection (index_groups.zig:51).
    #[test]
    fn prefix_continuation_closes_the_same_groups_after_rejection() {
        let accepted = append(2046, 3).unwrap();
        assert_eq!(
            accepted,
            Append {
                first_group: 511,
                new_groups: 1,
                pending_slots: 1
            }
        );
        let provisioned = append(2046, 6).unwrap();
        assert_eq!(provisioned.new_groups, 2);
        assert_eq!(append(2046, 6 - 3).unwrap(), accepted);
    }

    /// Upstream's walk: recall excludes the query group around the
    /// 2,048-token budget (index_groups.zig:57).
    #[test]
    fn recall_excludes_the_query_group() {
        assert_eq!(
            frontier(2047, 512).unwrap(),
            Frontier {
                visible_end: 2048,
                indexed_groups: 511,
                current_group_start: 2044,
                groups_to_recall: 511
            }
        );
        assert_eq!(
            frontier(2048, 512).unwrap(),
            Frontier {
                visible_end: 2049,
                indexed_groups: 512,
                current_group_start: 2048,
                groups_to_recall: 511
            }
        );
        // a zero budget and an overflowing slot refuse
        assert_eq!(frontier(0, 0), Err(Error::ZeroGroupBudget));
        assert_eq!(append(usize::MAX, 1), Err(Error::Overflow));
        assert_eq!(frontier(usize::MAX, 4), Err(Error::Overflow));
    }
}
