//! Exact stored proposal rows, budgeted before allocation; target weights are
//! never modified.
//!
//! Port of `zig/src/core/proposal_rows.zig` (103 lines). The storage source
//! and owned row buffers are the shared `proposal_row_storage` port; this
//! module adds the score view's validation/selection and the key partition
//! planner.

use crate::{bf16_topk as topk, tree_round as tree};

pub use crate::proposal_row_storage::{Dtype, Error as StorageError, Owned, Plane, Recipe, SideDtype, Source, Storage};

/// An explicit per-view pitch; padding is never visited by projection-result
/// selection (proposal_rows.zig:14 Scores).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Scores<'a> {
    pub dtype: Dtype,
    pub vocab: u32,
    pub logical: u32,
    pub stride: u32,
    pub ids: Option<&'a [u32]>,
}

/// The score view's refusals plus the shared proposal-row names
/// (proposal_rows.zig's error unions).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    ProposalBasisUnsupported,
    ProposalScoreShape,
    ProposalPaddingPick,
    ProposalNonfinite,
    BadTopKShape,
    ProposalRowShape,
    ProposalRowAlias,
    ProposalRowBudget,
    Overflow,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::ProposalBasisUnsupported => "ProposalBasisUnsupported",
            Error::ProposalScoreShape => "ProposalScoreShape",
            Error::ProposalPaddingPick => "ProposalPaddingPick",
            Error::ProposalNonfinite => "ProposalNonfinite",
            Error::BadTopKShape => "BadTopKShape",
            Error::ProposalRowShape => "ProposalRowShape",
            Error::ProposalRowAlias => "ProposalRowAlias",
            Error::ProposalRowBudget => "ProposalRowBudget",
            Error::Overflow => "Overflow",
        })
    }
}

impl std::error::Error for Error {}

impl Owned {
    /// The score view over these owned rows
    /// (proposal_row_storage.zig:113 scores for `proposal_rows.Scores`).
    #[must_use]
    pub fn scores(&self) -> Scores<'_> {
        Scores {
            dtype: if self.output_f32 {
                Dtype::F32
            } else {
                Dtype::Bf16
            },
            vocab: self.vocab,
            logical: self.ids.len() as u32,
            stride: self.physical,
            ids: Some(&self.ids),
        }
    }
}

impl<'a> Scores<'a> {
    /// Validate the view's dtype, logical width, pitch and id map
    /// (proposal_rows.zig:20 check).
    ///
    /// # Errors
    /// [`Error::ProposalBasisUnsupported`] for a non-bf16 view;
    /// [`Error::ProposalScoreShape`] for a zero/inverted width, a short
    /// stride, a wrong id count, an unsorted/duplicate id or an id past the
    /// vocabulary.
    pub fn check(&self) -> Result<(), Error> {
        if self.dtype != Dtype::Bf16 {
            return Err(Error::ProposalBasisUnsupported);
        }
        if self.logical == 0 || self.logical > self.vocab || self.stride < self.logical {
            return Err(Error::ProposalScoreShape);
        }
        if let Some(ids) = self.ids {
            if ids.len() != self.logical as usize {
                return Err(Error::ProposalScoreShape);
            }
            for (i, &id) in ids.iter().enumerate() {
                if id >= self.vocab || (i > 0 && id <= ids[i - 1]) {
                    return Err(Error::ProposalScoreShape);
                }
            }
        } else if self.logical != self.vocab {
            return Err(Error::ProposalScoreShape);
        }
        Ok(())
    }

    /// The vocabulary id of a logical column, refusing padding picks
    /// (proposal_rows.zig:28 global).
    ///
    /// # Errors
    /// [`Error::ProposalPaddingPick`] past `logical` (or for a malformed id
    /// map that lacks the column).
    pub fn global(&self, col: u32) -> Result<u32, Error> {
        if col >= self.logical {
            return Err(Error::ProposalPaddingPick);
        }
        match self.ids {
            Some(ids) => ids
                .get(col as usize)
                .copied()
                .ok_or(Error::ProposalPaddingPick),
            None => Ok(col),
        }
    }

    /// A GPU row reduction carries the top value, log-sum-exp and signed
    /// column bits, never a token id (proposal_rows.zig:32 pickBest).
    ///
    /// # Errors
    /// [`Error::ProposalNonfinite`] for a nonfinite top/log-sum-exp or a
    /// column outside `logical`, and [`Error::ProposalPaddingPick`] through
    /// the id map.
    pub fn pick_best(&self, reduced: [f32; 4]) -> Result<u32, Error> {
        let col = reduced[2].to_bits() as i32;
        if !reduced[0].is_finite()
            || !reduced[1].is_finite()
            || col < 0
            || col as u32 >= self.logical
        {
            return Err(Error::ProposalNonfinite);
        }
        self.global(col as u32)
    }

    /// Pick one BF16 score row's maximum through the view
    /// (proposal_rows.zig:39 pick).
    ///
    /// # Errors
    /// [`Error::ProposalBasisUnsupported`] for a non-bf16 view,
    /// [`Error::ProposalScoreShape`] for a wrong row pitch, or
    /// [`Error::ProposalNonfinite`] for a nonfinite row (or no finite pick).
    pub fn pick(&self, row: &[u16]) -> Result<u32, Error> {
        self.check()?;
        if row.len() != self.stride as usize {
            return Err(Error::ProposalScoreShape);
        }
        let p = tree::row_argmax(&row[..self.logical as usize]);
        if p.nonfinite != 0 || p.token == tree::INVALID_TOKEN {
            return Err(Error::ProposalNonfinite);
        }
        self.global(p.token)
    }

    /// The exact top-k of one BF16 score row, remapping its columns to
    /// vocabulary ids (proposal_rows.zig:46 best).
    ///
    /// # Errors
    /// [`Error::ProposalBasisUnsupported`] for a non-bf16 view,
    /// [`Error::ProposalScoreShape`] for a wrong row pitch,
    /// [`Error::BadTopKShape`] for an invalid `k`, or
    /// [`Error::ProposalNonfinite`] for a nonfinite row.
    pub fn best(&self, row: &[u16], k: u32) -> Result<topk::Row, Error> {
        self.check()?;
        if row.len() != self.stride as usize {
            return Err(Error::ProposalScoreShape);
        }
        let mut result = topk::oracle(&row[..self.logical as usize], k)
            .map_err(|_| Error::BadTopKShape)?;
        if result.nonfinite != 0 {
            return Err(Error::ProposalNonfinite);
        }
        for entry in &mut result.entries[..result.count as usize] {
            entry.token = self.global(entry.token)?;
        }
        Ok(result)
    }
}

/// Projection rows may share a batch only when every immutable view, role and
/// queue binding agrees (proposal_rows.zig:57 Key).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Key {
    pub generation: [u8; 32],
    pub binding: u64,
    pub logical: u32,
    pub stride: u32,
    pub hidden: u32,
    pub recipe: Recipe,
    pub queue: u64,
    pub rank: u32,
    pub full: bool,
    pub output_f32: bool,
}

impl Key {
    /// A key with upstream's defaults for the placement fields.
    #[must_use]
    pub fn new(
        generation: [u8; 32],
        binding: u64,
        logical: u32,
        stride: u32,
        hidden: u32,
        recipe: Recipe,
        queue: u64,
    ) -> Self {
        Key {
            generation,
            binding,
            logical,
            stride,
            hidden,
            recipe,
            queue,
            rank: 0,
            full: false,
            output_f32: false,
        }
    }
}

/// One equality group's slice in `Partition.order`
/// (proposal_rows.zig:69 Group).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Group {
    pub first: usize,
    pub count: usize,
}

/// The caller-retained deterministic grouping order
/// (proposal_rows.zig:70 Partition).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Partition<'a> {
    pub order: &'a [usize],
    pub groups: &'a [Group],
}

impl Partition<'_> {
    /// Scatter reordered rows back to their original positions
    /// (proposal_rows.zig:73 scatter). Upstream refuses a source/destination
    /// span shorter than the row bytes with `ProposalRowAlias`; that check is
    /// kept even though safe Rust borrows prevent true overlap.
    ///
    /// # Errors
    /// [`Error::ProposalRowShape`] for mismatched lengths or an out-of-range
    /// order entry, [`Error::ProposalRowAlias`] for overlapping spans, or
    /// [`Error::Overflow`] for an unrepresentable byte extent.
    pub fn scatter<T: Copy>(
        &self,
        packed_rows: &[T],
        original: &mut [T],
    ) -> Result<(), Error> {
        if packed_rows.len() != self.order.len() || original.len() != self.order.len() {
            return Err(Error::ProposalRowShape);
        }
        let a = packed_rows.as_ptr() as usize;
        let b = original.as_ptr() as usize;
        let distance = a.abs_diff(b);
        let extent = self
            .order
            .len()
            .checked_mul(std::mem::size_of::<T>())
            .ok_or(Error::Overflow)?;
        if distance < extent {
            return Err(Error::ProposalRowAlias);
        }
        for (value, &i) in packed_rows.iter().zip(self.order) {
            let slot = original.get_mut(i).ok_or(Error::ProposalRowShape)?;
            *slot = *value;
        }
        Ok(())
    }
}

/// Group equal keys in first-appearance order without heap allocation
/// (proposal_rows.zig:83 partition). The caller retains the order and group
/// buffers for the whole scatter.
///
/// # Errors
/// [`Error::ProposalRowBudget`] when either caller buffer holds fewer slots
/// than `keys`.
pub fn partition<'a>(
    keys: &[Key],
    order: &'a mut [usize],
    groups: &'a mut [Group],
) -> Result<Partition<'a>, Error> {
    if order.len() < keys.len() || groups.len() < keys.len() {
        return Err(Error::ProposalRowBudget);
    }
    let mut count: usize = 0;
    let mut used: usize = 0;
    for i in 0..keys.len() {
        let key = &keys[i];
        if keys[..i].iter().any(|before| before == key) {
            continue;
        }
        let first = used;
        for (j, other) in keys.iter().enumerate().skip(i) {
            if key == other {
                order[used] = j;
                used += 1;
            }
        }
        groups[count] = Group {
            first,
            count: used - first,
        };
        count += 1;
    }
    let order: &'a [usize] = &order[..used];
    let groups: &'a [Group] = &groups[..count];
    Ok(Partition { order, groups })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::proposal_legacy;

    fn full(vocab: u32) -> Scores<'static> {
        Scores {
            dtype: Dtype::Bf16,
            vocab,
            logical: vocab,
            stride: vocab,
            ids: None,
        }
    }

    /// Port-added: score-view validation covers dtype, width, pitch and the
    /// strictly increasing id map, and global refuses padding.
    #[test]
    fn scores_check_and_global_validation() {
        let ids = [2u32, 5, 9];
        let mapped = Scores {
            dtype: Dtype::Bf16,
            vocab: 10,
            logical: 3,
            stride: 4,
            ids: Some(&ids),
        };
        mapped.check().unwrap();
        assert_eq!(mapped.global(0), Ok(2));
        assert_eq!(mapped.global(2), Ok(9));
        assert_eq!(mapped.global(3), Err(Error::ProposalPaddingPick));
        assert_eq!(mapped.global(4), Err(Error::ProposalPaddingPick));

        assert_eq!(full(0).check(), Err(Error::ProposalScoreShape));
        assert_eq!(full(4).check(), Ok(()));
        assert_eq!(full(4).global(2), Ok(2));
        assert_eq!(full(4).global(4), Err(Error::ProposalPaddingPick));

        let mut wrong_dtype = full(4);
        wrong_dtype.dtype = Dtype::F32;
        assert_eq!(
            wrong_dtype.check(),
            Err(Error::ProposalBasisUnsupported)
        );
        assert_eq!(
            Scores { logical: 5, ..full(4) }.check(),
            Err(Error::ProposalScoreShape)
        );
        assert_eq!(
            Scores { stride: 3, ..full(4) }.check(),
            Err(Error::ProposalScoreShape)
        );
        assert_eq!(
            Scores { ids: None, logical: 3, stride: 4, ..full(4) }.check(),
            Err(Error::ProposalScoreShape)
        );
        assert_eq!(
            Scores { ids: Some(&ids[..2]), ..mapped }.check(),
            Err(Error::ProposalScoreShape)
        );
        let unsorted = [2u32, 9, 5];
        assert_eq!(
            Scores { ids: Some(&unsorted), ..mapped }.check(),
            Err(Error::ProposalScoreShape)
        );
        let duplicate = [2u32, 5, 5];
        assert_eq!(
            Scores { ids: Some(&duplicate), ..mapped }.check(),
            Err(Error::ProposalScoreShape)
        );
        let past_vocab = [2u32, 5, 10];
        assert_eq!(
            Scores { ids: Some(&past_vocab), ..mapped }.check(),
            Err(Error::ProposalScoreShape)
        );
    }

    /// Port-added: the GPU reduction pick decodes signed column bits and
    /// refuses nonfinite values or out-of-range columns.
    #[test]
    fn pick_best_decodes_column_bits_and_refuses_nonfinite() {
        let ids = [7u32, 11, 13];
        let mapped = Scores {
            dtype: Dtype::Bf16,
            vocab: 16,
            logical: 3,
            stride: 4,
            ids: Some(&ids),
        };
        let reduced = [1.5f32, 2.5, f32::from_bits(2i32 as u32), 0.0];
        assert_eq!(mapped.pick_best(reduced), Ok(13));
        let reduced = [1.5f32, 2.5, f32::from_bits(0i32 as u32), 0.0];
        assert_eq!(mapped.pick_best(reduced), Ok(7));
        let reduced = [1.5f32, 2.5, f32::from_bits(3i32 as u32), 0.0];
        assert_eq!(mapped.pick_best(reduced), Err(Error::ProposalNonfinite));
        let reduced = [1.5f32, 2.5, f32::from_bits((-1i32) as u32), 0.0];
        assert_eq!(mapped.pick_best(reduced), Err(Error::ProposalNonfinite));
        let reduced = [f32::NAN, 2.5, f32::from_bits(0), 0.0];
        assert_eq!(mapped.pick_best(reduced), Err(Error::ProposalNonfinite));
        let reduced = [1.5f32, f32::INFINITY, f32::from_bits(0), 0.0];
        assert_eq!(mapped.pick_best(reduced), Err(Error::ProposalNonfinite));
        // no ids: a column is its own id.
        let plain = full(4);
        assert_eq!(
            plain.pick_best([0.0, 0.0, f32::from_bits(3), 0.0]),
            Ok(3)
        );
    }

    /// Port-added: BF16 row argmax and top-k visit only the logical columns
    /// (never padding), map ids, and preserve tie and nonfinite behaviour.
    #[test]
    fn pick_and_best_visit_only_logical_columns_and_map_ids() {
        let ids = [7u32, 11, 13];
        let mapped = Scores {
            dtype: Dtype::Bf16,
            vocab: 16,
            logical: 3,
            stride: 5,
            ids: Some(&ids),
        };
        // columns: 7 -> 1.0, 11 -> 2.0, 13 -> 2.0 (tie picks earlier), padding huge.
        let row = [0x3f80u16, 0x4000, 0x4000, 0x7f80, 0x7f80];
        assert_eq!(mapped.pick(&row), Ok(11));
        let best = mapped.best(&row, 2).unwrap();
        assert_eq!(best.count, 2);
        assert_eq!(best.nonfinite, 0);
        assert_eq!(best.entries[0].token, 11);
        assert_eq!(best.entries[1].token, 13);
        assert_eq!(best.entries[0].score, 2.0);

        let mut wrong_pitch = row.to_vec();
        wrong_pitch.pop();
        assert_eq!(mapped.pick(&wrong_pitch), Err(Error::ProposalScoreShape));
        assert_eq!(mapped.best(&wrong_pitch, 2).map(|_| ()), Err(Error::ProposalScoreShape));
        assert_eq!(mapped.best(&row, 0).map(|_| ()), Err(Error::BadTopKShape));
        assert_eq!(mapped.best(&row, 17).map(|_| ()), Err(Error::BadTopKShape));

        // A nonfinite logical column refuses pick and top-k even with finite others.
        let nan_row = [0x3f80u16, 0x7fc1, 0x4000, 0, 0];
        assert_eq!(mapped.pick(&nan_row), Err(Error::ProposalNonfinite));
        assert_eq!(
            mapped.best(&nan_row, 2).map(|_| ()),
            Err(Error::ProposalNonfinite)
        );
        // A nonfinite padding column is never visited.
        let pad_nan = [0x3f80u16, 0x4000, 0x3f80, 0x7fc1, 0xff80];
        assert_eq!(mapped.pick(&pad_nan), Ok(11));
        assert_eq!(mapped.best(&pad_nan, 1).unwrap().entries[0].token, 11);

        let mut wrong_dtype = mapped;
        wrong_dtype.dtype = Dtype::F32;
        assert_eq!(wrong_dtype.pick(&row), Err(Error::ProposalBasisUnsupported));
        assert_eq!(
            wrong_dtype.best(&row, 1).map(|_| ()),
            Err(Error::ProposalBasisUnsupported)
        );
    }

    fn key(id: u8, queue: u64) -> Key {
        Key::new([id; 32], u64::from(id), 4, 4, 8, Recipe::QlinearDecode, queue)
    }

    /// Port-added: partition groups equal keys in first-appearance order and
    /// refuses short caller buffers.
    #[test]
    fn partition_groups_in_first_appearance_order() {
        let keys = [key(1, 0), key(2, 0), key(1, 0), key(1, 1), key(2, 0)];
        let mut order = [99usize; 5];
        let mut groups = [Group { first: 0, count: 0 }; 5];
        let p = partition(&keys, &mut order, &mut groups).unwrap();
        assert_eq!(p.order, &[0, 2, 1, 4, 3]);
        assert_eq!(
            p.groups,
            &[
                Group { first: 0, count: 2 },
                Group { first: 2, count: 2 },
                Group { first: 4, count: 1 },
            ]
        );
        assert_eq!(order, [0, 2, 1, 4, 3]);
        assert_eq!(groups[0], Group { first: 0, count: 2 });

        let mut short_order = [0usize; 4];
        let mut full_groups = [Group { first: 0, count: 0 }; 5];
        assert_eq!(
            partition(&keys, &mut short_order, &mut full_groups).map(|_| ()),
            Err(Error::ProposalRowBudget)
        );
        let mut full_order = [0usize; 5];
        let mut short_groups = [Group { first: 0, count: 0 }; 4];
        assert_eq!(
            partition(&keys, &mut full_order, &mut short_groups).map(|_| ()),
            Err(Error::ProposalRowBudget)
        );

        // Every Key field participates in equality.
        let mut differing = key(1, 0);
        differing.rank = 1;
        let keys2 = [key(1, 0), differing];
        let mut order2 = [0usize; 2];
        let mut groups2 = [Group { first: 0, count: 0 }; 2];
        let p2 = partition(&keys2, &mut order2, &mut groups2).unwrap();
        assert_eq!(p2.order, &[0, 1]);
        assert_eq!(p2.groups.len(), 2);
        for change in 0..3 {
            let mut other = key(1, 0);
            match change {
                0 => other.full = true,
                1 => other.output_f32 = true,
                _ => other.queue = 9,
            }
            assert_ne!(other, key(1, 0));
        }
        // Unequal strides, hidden sizes, bindings, generations and recipes split too.
        let mut other = key(1, 0);
        other.logical = 5;
        assert_ne!(other, key(1, 0));
        other = key(1, 0);
        other.stride = 5;
        assert_ne!(other, key(1, 0));
        other = key(1, 0);
        other.hidden = 9;
        assert_ne!(other, key(1, 0));
        other = key(1, 0);
        other.binding = 99;
        assert_ne!(other, key(1, 0));
        other = key(1, 0);
        other.recipe = Recipe::QlinearPrompt;
        assert_ne!(other, key(1, 0));
        other = key(1, 0);
        other.generation[0] ^= 1;
        assert_ne!(other, key(1, 0));

        let p3 = partition(&[], &mut [], &mut []).unwrap();
        assert!(p3.order.is_empty() && p3.groups.is_empty());
    }

    /// Port-added: scatter writes packed_rows[i] to original[order[i]] and
    /// refuses mismatched lengths.
    #[test]
    fn scatter_reorders_rows_by_partition_order() {
        let keys = [key(1, 0), key(2, 0), key(1, 0)];
        let mut order = [0usize; 3];
        let mut groups = [Group { first: 0, count: 0 }; 3];
        let p = partition(&keys, &mut order, &mut groups).unwrap();
        // packed follows p.order: original rows 0,2,1.
        let packed = [10u32, 20, 30];
        let mut original = [0u32; 3];
        p.scatter(&packed, &mut original).unwrap();
        assert_eq!(original, [10, 30, 20]);

        let short_packed = [0u32; 2];
        assert_eq!(
            p.scatter(&short_packed, &mut original),
            Err(Error::ProposalRowShape)
        );
        let mut short_original = [0u32; 2];
        assert_eq!(
            p.scatter(&packed, &mut short_original),
            Err(Error::ProposalRowShape)
        );
        let bad = Partition {
            order: &[0, 3, 1],
            groups: p.groups,
        };
        assert_eq!(bad.scatter(&packed, &mut original), Err(Error::ProposalRowShape));
        let empty = Partition {
            order: &[],
            groups: &[],
        };
        empty.scatter::<u32>(&[], &mut []).unwrap();
    }

    /// Port-added: the owned rows expose the full score view with the
    /// artifact's ids and the padded physical pitch.
    #[test]
    fn owned_scores_view_carries_ids_and_physical_stride() {
        let artifact = proposal_legacy::artifact(
            &[1, 3, 5],
            &proposal_legacy::Layout {
                vocab: 6,
                hidden: 64,
                format: "bf16".to_owned(),
                group: 0,
                scale_recipe: "test".to_owned(),
            },
        )
        .unwrap();
        let row = 64usize * 2;
        let codes = vec![0u8; 6 * row];
        let source = Source::new(
            artifact.identity().clone(),
            Storage::Bf16,
            Recipe::QlinearDecode,
            Plane { bytes: &codes, stride: row },
        );
        let owned = source
            .extract(&artifact, 2, source.price(&artifact, 2).unwrap())
            .unwrap();
        let view = owned.scores();
        assert_eq!(view.dtype, Dtype::Bf16);
        assert_eq!((view.vocab, view.logical, view.stride), (6, 3, 4));
        assert_eq!(view.ids, Some(&[1, 3, 5][..]));
        view.check().unwrap();
    }
}
