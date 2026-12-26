//! Shapes for scoring completed index groups and expanding their token
//! positions.
//!
//! Port of `zig/src/families/hy4_flash/index_recall.zig` (48 lines).

/// Upstream: `index_recall.zig:5  pub const heads`.
pub const HEADS: usize = 16;
/// Upstream: `index_recall.zig:6  pub const width`.
pub const WIDTH: usize = 128;
/// `1 / sqrt(heads * width)` (`index_recall.zig:7`).
pub const HEAD_SCALE: f32 = 0.022_097_087;

/// The module's refusals (upstream's error set plus `groups.frontier`'s).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadHy4RecallShape,
    ShortHy4RecallScores,
    ZeroGroupBudget,
    Overflow,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::BadHy4RecallShape => "BadHy4RecallShape",
            Error::ShortHy4RecallScores => "ShortHy4RecallScores",
            Error::ZeroGroupBudget => "ZeroGroupBudget",
            Error::Overflow => "Overflow",
        })
    }
}

impl std::error::Error for Error {}

impl From<crate::index_groups::Error> for Error {
    fn from(e: crate::index_groups::Error) -> Self {
        match e {
            crate::index_groups::Error::Overflow => Error::Overflow,
            crate::index_groups::Error::ZeroGroupBudget => Error::ZeroGroupBudget,
        }
    }
}

/// A group's location in the compressed key arena and the query's logical
/// token position.
///
/// Upstream: `index_recall.zig:10  pub const Row`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct Row {
    pub group_base: u32,
    pub token: u32,
}

/// Upstream: `index_recall.zig:15  pub const Shape`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct Shape {
    pub rows: u32,
    pub score_groups: u32,
    pub group_budget: u32,
}

impl Shape {
    /// Upstream: `index_recall.zig:20  Shape.check`.
    ///
    /// # Errors
    /// [`Error::BadHy4RecallShape`] outside the kernel's bounds.
    pub fn check(self) -> Result<(), Error> {
        if self.rows == 0
            || self.rows > u32::from(u16::MAX)
            || self.score_groups == 0
            || self.score_groups > 65_536
            || self.group_budget < 2
            || self.group_budget > 512
        {
            return Err(Error::BadHy4RecallShape);
        }
        Ok(())
    }

    /// Upstream: `index_recall.zig:28  Shape.tokenStride`.
    #[must_use]
    pub fn token_stride(self) -> u32 {
        self.group_budget * crate::index_groups::SLOTS as u32
    }

    /// Upstream: `index_recall.zig:32  Shape.scoreBytes`.
    #[must_use]
    pub fn score_bytes(self) -> usize {
        self.rows as usize * self.score_groups as usize * std::mem::size_of::<f32>()
    }

    /// Upstream: `index_recall.zig:36  Shape.tokenCount`.
    ///
    /// # Errors
    /// The shape or frontier refusal, or [`Error::ShortHy4RecallScores`] when
    /// the recall needs more score groups than the shape scores.
    pub fn token_count(self, token: u32) -> Result<u32, Error> {
        self.check()?;
        let recall =
            crate::index_groups::frontier(token as usize, self.group_budget as usize)?;
        if recall.indexed_groups as u32 > self.score_groups {
            return Err(Error::ShortHy4RecallScores);
        }
        let count = recall.groups_to_recall * crate::index_groups::SLOTS
            + recall.visible_end
            - recall.current_group_start;
        u32::try_from(count).map_err(|_| Error::Overflow)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: index_recall.zig:42 "the current group's first token consumes
    /// a new key at the recall edge".
    #[test]
    fn the_current_groups_first_token_consumes_a_new_key_at_the_recall_edge() {
        let shape = Shape {
            rows: 1,
            score_groups: 513,
            group_budget: 512,
        };
        assert_eq!(shape.token_stride(), 2048);
        assert_eq!(shape.token_count(2047).unwrap(), 2048);
        assert_eq!(shape.token_count(2048).unwrap(), 2045);
        assert_eq!(shape.token_count(2051).unwrap(), 2048);
    }

    /// Port-added: an out-of-range shape and too few score groups are refused.
    #[test]
    fn port_added_recall_refuses_bad_shape_and_short_scores() {
        let bad = Shape {
            rows: 0,
            score_groups: 1,
            group_budget: 2,
        };
        assert_eq!(bad.check(), Err(Error::BadHy4RecallShape));
        let short = Shape {
            rows: 1,
            score_groups: 4,
            group_budget: 8,
        };
        assert_eq!(short.token_count(64), Err(Error::ShortHy4RecallScores));
        assert_eq!(short.score_bytes(), 16);
    }
}
