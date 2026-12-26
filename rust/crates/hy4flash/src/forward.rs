//! Pack lane requests into the buffers used by the native target and DFly2
//! graph.
//!
//! Port of `zig/src/families/hy4_flash/forward.zig` (136 lines).

use crate::attention_slots::{Cache, Error as SlotError};
use crate::index_groups::{self, SLOTS};

/// The module's refusals (upstream's error set).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    ShortHy4ForwardRows,
    Hy4PositionTooLarge,
    ShortHy4KeyList,
    Hy4IndexRowsRequired,
    BadHy4RetainedCount,
    BadHy4CachePage,
    BadHy4CacheSlot,
    NonCausalHy4Key,
    ZeroGroupBudget,
    Overflow,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::ShortHy4ForwardRows => "ShortHy4ForwardRows",
            Error::Hy4PositionTooLarge => "Hy4PositionTooLarge",
            Error::ShortHy4KeyList => "ShortHy4KeyList",
            Error::Hy4IndexRowsRequired => "Hy4IndexRowsRequired",
            Error::BadHy4RetainedCount => "BadHy4RetainedCount",
            Error::BadHy4CachePage => "BadHy4CachePage",
            Error::BadHy4CacheSlot => "BadHy4CacheSlot",
            Error::NonCausalHy4Key => "NonCausalHy4Key",
            Error::ZeroGroupBudget => "ZeroGroupBudget",
            Error::Overflow => "Overflow",
        })
    }
}

impl std::error::Error for Error {}

impl From<SlotError> for Error {
    fn from(e: SlotError) -> Self {
        match e {
            SlotError::BadHy4CachePage => Error::BadHy4CachePage,
            SlotError::BadHy4CacheSlot => Error::BadHy4CacheSlot,
            SlotError::ShortHy4KeyList => Error::ShortHy4KeyList,
            SlotError::NonCausalHy4Key => Error::NonCausalHy4Key,
        }
    }
}

impl From<index_groups::Error> for Error {
    fn from(e: index_groups::Error) -> Self {
        match e {
            index_groups::Error::Overflow => Error::Overflow,
            index_groups::Error::ZeroGroupBudget => Error::ZeroGroupBudget,
        }
    }
}

/// Upstream: `forward.zig:6  pub const Query`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Query {
    pub token: u32,
    pub coordinates: [i32; 3],
    pub media: bool,
}

/// Upstream: `forward.zig:12  pub const Lane`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Lane<'a> {
    /// Reused or freshly prefetched prefix; speculative rows are supplied
    /// separately.
    pub prefix: &'a [u32],
    pub queries: &'a [Query],
    pub cache: Cache<'a>,
}

/// The metadata rows a lane's queries stage into.
///
/// Upstream: `forward.zig:19  pub const Rows`.
pub struct Rows<'a> {
    pub ids: &'a mut [u32],
    pub coordinates: &'a mut [[i32; 3]],
    pub windows: &'a mut [[u32; 3]],
    pub media: &'a mut [u32],
    pub writes: &'a mut [u32],
}

impl Rows<'_> {
    /// Metadata is identical for a lane in a solo batch or one that shares the
    /// forward (`forward.zig:28  Rows.stage`).
    ///
    /// # Errors
    /// [`Error::ShortHy4ForwardRows`] when the output rows run out,
    /// [`Error::Hy4PositionTooLarge`] past `u32`, or a cache slot refusal.
    pub fn stage(&mut self, lanes: &[Lane<'_>], pad: u32) -> Result<usize, Error> {
        let mut row: usize = 0;
        for lane in lanes {
            for (i, q) in lane.queries.iter().enumerate() {
                if row >= self.ids.len()
                    || row >= self.coordinates.len()
                    || row >= self.windows.len()
                    || row >= self.media.len()
                    || row >= self.writes.len()
                {
                    return Err(Error::ShortHy4ForwardRows);
                }
                let position = lane
                    .prefix
                    .len()
                    .checked_add(i)
                    .ok_or(Error::Hy4PositionTooLarge)?;
                let pos = u32::try_from(position).map_err(|_| Error::Hy4PositionTooLarge)?;
                self.ids[row] = q.token;
                self.coordinates[row] = q.coordinates;
                self.windows[row][0] = q.token;
                for lag in 1..3usize {
                    self.windows[row][lag] = if lag <= i {
                        lane.queries[i - lag].token
                    } else if lag <= position {
                        lane.prefix[position - lag]
                    } else {
                        pad
                    };
                }
                self.media[row] = u32::from(q.media);
                self.writes[row] = lane.cache.slot(pos)?;
                row += 1;
            }
        }
        Ok(row)
    }
}

/// Upstream: `forward.zig:57  pub const Attention`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Attention<'a> {
    Sliding(u32),
    Sparse {
        group_budget: u32,
        /// Selected logical token indices for rows beyond the all-keys
        /// frontier.
        retained: &'a [&'a [i32]],
    },
}

/// Upstream: `forward.zig:67  pub const Keys`.
pub struct Keys<'a> {
    pub slots: &'a mut [u32],
    pub counts: &'a mut [u32],
    pub stride: u32,
}

impl Keys<'_> {
    /// Upstream: `forward.zig:72  Keys.stage`.
    ///
    /// # Errors
    /// [`Error::ShortHy4KeyList`] for a zero stride or short buffers,
    /// [`Error::Hy4PositionTooLarge`] past `u32`,
    /// [`Error::Hy4IndexRowsRequired`] for a sparse row past the frontier
    /// without retained indices, [`Error::BadHy4RetainedCount`] when the
    /// retained count misses the expected frontier count, or a cache/frontier
    /// refusal.
    pub fn stage(&mut self, lanes: &[Lane<'_>], mode: Attention<'_>) -> Result<usize, Error> {
        if self.stride == 0 {
            return Err(Error::ShortHy4KeyList);
        }
        let stride = self.stride as usize;
        let mut row: usize = 0;
        for lane in lanes {
            for i in 0..lane.queries.len() {
                if row >= self.counts.len() || row >= self.slots.len() / stride {
                    return Err(Error::ShortHy4KeyList);
                }
                let lo = row * stride;
                let buffer = &mut self.slots[lo..lo + stride];
                let position = lane
                    .prefix
                    .len()
                    .checked_add(i)
                    .ok_or(Error::Hy4PositionTooLarge)?;
                let end_usize = position
                    .checked_add(1)
                    .ok_or(Error::Hy4PositionTooLarge)?;
                let end = u32::try_from(end_usize).map_err(|_| Error::Hy4PositionTooLarge)?;
                self.counts[row] = match mode {
                    Attention::Sliding(window) => lane.cache.sliding(end, window, buffer)?,
                    Attention::Sparse {
                        group_budget,
                        retained,
                    } => {
                        let f = index_groups::frontier(position, group_budget as usize)?;
                        if f.groups_to_recall == f.indexed_groups {
                            lane.cache.sliding(end, end, buffer)?
                        } else {
                            let positions = retained
                                .get(row)
                                .ok_or(Error::Hy4IndexRowsRequired)?;
                            let n = lane.cache.retained(end, positions, buffer)?;
                            let expected = f.groups_to_recall * SLOTS
                                + f.visible_end
                                - f.current_group_start;
                            if n as usize != expected {
                                return Err(Error::BadHy4RetainedCount);
                            }
                            n
                        }
                    }
                };
                row += 1;
            }
        }
        Ok(row)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Upstream: forward.zig:97 "sharing a target pass preserves tokenizer
    /// history and physical cache isolation".
    #[test]
    fn sharing_a_target_pass_preserves_tokenizer_history_and_physical_cache_isolation() {
        let one = Lane {
            prefix: &[7, 8, 9],
            queries: &[
                Query {
                    token: 20,
                    coordinates: [3, 7, 10],
                    media: true,
                },
                Query {
                    token: 21,
                    coordinates: [4, 4, 4],
                    media: false,
                },
            ],
            cache: Cache {
                page_bases: &[16, 32],
                page_tokens: 4,
                capacity: 64,
            },
        };
        let two = Lane {
            prefix: &[11],
            queries: &[Query {
                token: 22,
                coordinates: [1, 1, 1],
                media: false,
            }],
            cache: Cache {
                page_bases: &[48],
                page_tokens: 4,
                capacity: 64,
            },
        };
        let mut ids = [0u32; 3];
        let mut coords = [[0i32; 3]; 3];
        let mut windows = [[0u32; 3]; 3];
        let mut media = [0u32; 3];
        let mut writes = [0u32; 3];
        let mut rows = Rows {
            ids: &mut ids,
            coordinates: &mut coords,
            windows: &mut windows,
            media: &mut media,
            writes: &mut writes,
        };
        assert_eq!(rows.stage(&[two, one], 2).unwrap(), 3);
        assert_eq!(ids, [22, 20, 21]);
        assert_eq!(writes, [49, 19, 32]);
        assert_eq!(windows[2], [21, 20, 9]);
        assert_eq!(media, [0, 1, 0]);
        assert_eq!(coords[1], [3, 7, 10]);

        let mut keys = [0u32; 3 * 4];
        let mut counts = [0u32; 3];
        let mut k = Keys {
            slots: &mut keys,
            counts: &mut counts,
            stride: 4,
        };
        assert_eq!(k.stage(&[two, one], Attention::Sliding(4)).unwrap(), 3);
        assert_eq!(&keys[8..], &[17, 18, 19, 32]);
        assert_eq!(counts, [2, 4, 4]);

        let mut rows = Rows {
            ids: &mut ids,
            coordinates: &mut coords,
            windows: &mut windows,
            media: &mut media,
            writes: &mut writes,
        };
        assert_eq!(rows.stage(&[one], 2).unwrap(), 2);
        assert_eq!(windows[1], [21, 20, 9]);
        assert_eq!(&writes[0..2], &[19, 32]);
        let mut sparse_keys = [0u32; 12];
        let mut sparse_counts = [0u32; 3];
        let mut sparse = Keys {
            slots: &mut sparse_keys,
            counts: &mut sparse_counts,
            stride: 4,
        };
        assert_eq!(
            sparse.stage(
                &[one],
                Attention::Sparse {
                    group_budget: 1,
                    retained: &[],
                }
            ),
            Err(Error::Hy4IndexRowsRequired)
        );
    }
}
