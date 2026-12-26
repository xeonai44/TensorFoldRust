//! Exact partitions of Hy4-flash attention heads and routed experts.
//!
//! Port of the host pure half of `zig/src/families/hy4_flash/rank_weights.zig`
//! (142 lines): [`Range`] and its span math. `Attention::load`,
//! `Experts::load` and `affine` need the checkpoint loader (absent in this
//! crate) and are not ported.

/// The module's refusals (upstream's error set).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    BadHy4Rank,
    UnevenSplit,
    BadHy4ExpertLayer,
    BadHy4ProjectionWidth,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::BadHy4Rank => "BadHy4Rank",
            Error::UnevenSplit => "UnevenSplit",
            Error::BadHy4ExpertLayer => "BadHy4ExpertLayer",
            Error::BadHy4ProjectionWidth => "BadHy4ProjectionWidth",
        })
    }
}

impl std::error::Error for Error {}

impl From<tensorfold_core::quant::slice::UnevenSplit> for Error {
    fn from(_: tensorfold_core::quant::slice::UnevenSplit) -> Self {
        Error::UnevenSplit
    }
}

/// Upstream: `rank_weights.zig:12  pub const Range`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Range {
    pub first: usize,
    pub count: usize,
}

impl Range {
    /// Upstream: `rank_weights.zig:17  Range.init`.
    ///
    /// # Errors
    /// [`Error::BadHy4Rank`] for a zero world, a rank past it or an empty
    /// whole, or the slice module's uneven-split refusal.
    pub fn init(
        whole: usize,
        rank: tensorfold_core::quant::slice::Rank,
        name: &str,
    ) -> Result<Range, Error> {
        if rank.world == 0 || rank.rank >= rank.world || whole == 0 {
            return Err(Error::BadHy4Rank);
        }
        let count = tensorfold_core::quant::slice::even(whole, rank.world, name)?;
        Ok(Range {
            first: rank.rank * count,
            count,
        })
    }

    /// Upstream: `rank_weights.zig:24  Range.span`.
    #[must_use]
    pub fn span(self, width: usize) -> tensorfold_core::quant::slice::Span {
        tensorfold_core::quant::slice::Span {
            from: self.first * width,
            to: (self.first + self.count) * width,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensorfold_core::quant::slice::{Rank, Span};

    /// Upstream: rank_weights.zig:136 "both rank cuts align attention and
    /// routed expert partitions".
    #[test]
    fn both_rank_cuts_align_attention_and_routed_expert_partitions() {
        assert_eq!(
            Range::init(32, Rank { rank: 1, world: 2 }, "sparse").unwrap(),
            Range {
                first: 16,
                count: 16
            }
        );
        assert_eq!(
            Range::init(64, Rank { rank: 0, world: 2 }, "sliding").unwrap(),
            Range {
                first: 0,
                count: 32
            }
        );
        let ids = Range::init(512, Rank { rank: 1, world: 2 }, "experts").unwrap();
        assert_eq!(
            ids.span(1),
            Span {
                from: 256,
                to: 512
            }
        );
        assert_eq!(
            Range::init(32, Rank { rank: 0, world: 0 }, "sparse"),
            Err(Error::BadHy4Rank)
        );
    }

    /// Port-added: a rank past the world and an uneven split are refused.
    #[test]
    fn port_added_range_refuses_bad_rank_and_uneven_split() {
        assert_eq!(
            Range::init(32, Rank { rank: 2, world: 2 }, "sparse"),
            Err(Error::BadHy4Rank)
        );
        assert_eq!(
            Range::init(5, Rank { rank: 0, world: 2 }, "sparse"),
            Err(Error::UnevenSplit)
        );
    }
}
