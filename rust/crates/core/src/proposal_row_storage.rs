//! Exact stored row planes and owned layout, independent of backend selection
//! module ownership.
//!
//! Port of `zig/src/core/proposal_row_storage.zig` (125 lines). The upstream
//! generic `Views(ScoreView)` keeps pack-only users from importing a
//! backend's named selector; here `Owned::shape` exposes the storage metadata
//! view and [`crate::proposal_rows`] adds `Owned::scores` for the full score
//! view.

use crate::proposal_vocab as pv;

/// The stored weight storage kind (proposal_row_storage.zig:4 Storage).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Storage {
    Bf16,
    Affine,
    Unsupported,
}

/// The projection recipe (proposal_row_storage.zig:5 Recipe).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Recipe {
    QlinearDecode,
    QlinearPrompt,
    AffineMm,
    Unsupported,
}

/// The dtype of an affine side plane (proposal_row_storage.zig:6 SideDtype).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum SideDtype {
    #[default]
    Unknown,
    Bf16,
    F16,
    F32,
}

/// One borrowed row plane with its per-row pitch
/// (proposal_row_storage.zig:7 Plane).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Plane<'a> {
    pub bytes: &'a [u8],
    pub stride: usize,
}

/// The metadata view's element dtype (`Shape.dtype` /
/// `proposal_rows.Scores.dtype`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Dtype {
    #[default]
    Bf16,
    F32,
}

/// The pack-only metadata view (proposal_row_storage.zig:8 Shape).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape<'a> {
    pub dtype: Dtype,
    pub vocab: u32,
    pub logical: u32,
    pub stride: u32,
    pub ids: Option<&'a [u32]>,
}

/// The storage's refusals (upstream's error set: proposal row errors plus
/// `proposal_vocab`'s tile refusal and arithmetic overflow).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    ProposalIdentityMismatch,
    ProposalPlacementUnsupported,
    ProposalBasisUnsupported,
    ProposalRowShape,
    ProposalRowBudget,
    InvalidTile,
    Overflow,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Error::ProposalIdentityMismatch => "ProposalIdentityMismatch",
            Error::ProposalPlacementUnsupported => "ProposalPlacementUnsupported",
            Error::ProposalBasisUnsupported => "ProposalBasisUnsupported",
            Error::ProposalRowShape => "ProposalRowShape",
            Error::ProposalRowBudget => "ProposalRowBudget",
            Error::InvalidTile => "InvalidTile",
            Error::Overflow => "Overflow",
        })
    }
}

impl std::error::Error for Error {}

/// One stored proposal basis to gather from a full checkpoint head
/// (proposal_row_storage.zig:13 Source).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Source<'a> {
    pub identity: pv::Identity,
    pub storage: Storage,
    pub recipe: Recipe,
    pub codes: Plane<'a>,
    pub scales: Plane<'a>,
    pub biases: Plane<'a>,
    pub scale_dtype: SideDtype,
    pub bias_dtype: SideDtype,
    pub ranks: u32,
    pub queue: u64,
    pub tied: bool,
    pub output_f32: bool,
}

impl<'a> Source<'a> {
    /// A source with upstream's field defaults.
    #[must_use]
    pub fn new(identity: pv::Identity, storage: Storage, recipe: Recipe, codes: Plane<'a>) -> Self {
        Source {
            identity,
            storage,
            recipe,
            codes,
            scales: Plane::default(),
            biases: Plane::default(),
            scale_dtype: SideDtype::Unknown,
            bias_dtype: SideDtype::Unknown,
            ranks: 1,
            queue: 0,
            tied: false,
            output_f32: false,
        }
    }

    /// Validate the source against `artifact` and price the gathered rows
    /// (proposal_row_storage.zig:27 layout).
    fn layout(&self, artifact: &pv::Artifact, tile: u32) -> Result<Layout, Error> {
        if !artifact.matches(&self.identity) {
            return Err(Error::ProposalIdentityMismatch);
        }
        if self.ranks != 1 {
            return Err(Error::ProposalPlacementUnsupported);
        }
        if self.storage == Storage::Unsupported || self.recipe == Recipe::Unsupported {
            return Err(Error::ProposalBasisUnsupported);
        }
        let h = self.identity.hidden;
        let mut bits: u8 = 16;
        let mut side: usize = 0;
        match self.storage {
            Storage::Bf16 => {
                if self.identity.format != "bf16" || self.identity.group != 0 {
                    return Err(Error::ProposalBasisUnsupported);
                }
            }
            Storage::Affine => {
                if self.scale_dtype != SideDtype::Bf16 || self.bias_dtype != SideDtype::Bf16 {
                    return Err(Error::ProposalBasisUnsupported);
                }
                let Some(rest) = self.identity.format.strip_prefix("affine") else {
                    return Err(Error::ProposalBasisUnsupported);
                };
                let parsed: u8 = rest
                    .parse()
                    .map_err(|_| Error::ProposalBasisUnsupported)?;
                bits = parsed;
                let valid_bits = matches!(bits, 2 | 3 | 4 | 5 | 6 | 8)
                    || (artifact.is_legacy() && bits == 7);
                if !valid_bits || self.identity.group == 0 || h % self.identity.group != 0 {
                    return Err(Error::ProposalBasisUnsupported);
                }
                side = ((h / self.identity.group) as usize)
                    .checked_mul(2)
                    .ok_or(Error::Overflow)?;
            }
            Storage::Unsupported => unreachable!(),
        }
        let row_bits = (h as usize)
            .checked_mul(bits as usize)
            .ok_or(Error::Overflow)?;
        if row_bits == 0 || row_bits % 8 != 0 {
            return Err(Error::ProposalRowShape);
        }
        let row = row_bits / 8;
        plane(self.codes, self.identity.vocab, row)?;
        if side == 0 {
            if !self.scales.bytes.is_empty() || !self.biases.bytes.is_empty() {
                return Err(Error::ProposalRowShape);
            }
        } else {
            plane(self.scales, self.identity.vocab, side)?;
            plane(self.biases, self.identity.vocab, side)?;
        }
        let physical = artifact
            .physical_count(tile)
            .map_err(|_| Error::InvalidTile)?;
        let per_row = row
            .checked_add(side.checked_mul(2).ok_or(Error::Overflow)?)
            .ok_or(Error::Overflow)?;
        let bytes = (physical as usize)
            .checked_mul(per_row)
            .ok_or(Error::Overflow)?
            .checked_add(
                artifact
                    .ids()
                    .len()
                    .checked_mul(4)
                    .ok_or(Error::Overflow)?,
            )
            .ok_or(Error::Overflow)?;
        Ok(Layout {
            row,
            side,
            physical,
            bits,
            bytes,
        })
    }

    /// The exact bytes `extract` needs (proposal_row_storage.zig:61 price).
    ///
    /// # Errors
    /// The identity, placement, basis, plane shape, tile or overflow
    /// refusals of [`Self::extract`].
    pub fn price(&self, artifact: &pv::Artifact, tile: u32) -> Result<usize, Error> {
        Ok(self.layout(artifact, tile)?.bytes)
    }

    /// Gather the artifact's logical rows, padding to `tile` and requiring
    /// the budget before copying anything (proposal_row_storage.zig:64
    /// extract).
    ///
    /// # Errors
    /// [`Error::ProposalRowBudget`] when the exact size exceeds `budget`, or
    /// any identity, placement, basis, plane shape, tile, budget or overflow
    /// refusal.
    pub fn extract(
        &self,
        artifact: &pv::Artifact,
        tile: u32,
        budget: usize,
    ) -> Result<Owned, Error> {
        let l = self.layout(artifact, tile)?;
        if l.bytes > budget {
            return Err(Error::ProposalRowBudget);
        }
        let ids = artifact.ids().to_vec();
        let codes = copy(self.codes, &ids, l.row, l.physical)?;
        let scales = copy(self.scales, &ids, l.side, l.physical)?;
        let biases = copy(self.biases, &ids, l.side, l.physical)?;
        Ok(Owned {
            ids,
            codes,
            scales,
            biases,
            vocab: self.identity.vocab,
            hidden: self.identity.hidden,
            bits: l.bits,
            group: self.identity.group,
            storage: self.storage,
            recipe: self.recipe,
            physical: l.physical,
            fingerprint: artifact.fingerprint,
            queue: self.queue,
            tied: self.tied,
            output_f32: self.output_f32,
        })
    }
}

/// The priced layout (proposal_row_storage.zig:77 Layout).
struct Layout {
    row: usize,
    side: usize,
    physical: u32,
    bits: u8,
    bytes: usize,
}

/// Check a plane covers every row's needed bytes
/// (proposal_row_storage.zig:78 plane).
fn plane(p: Plane<'_>, rows: u32, row: usize) -> Result<(), Error> {
    if rows == 0 || p.stride < row {
        return Err(Error::ProposalRowShape);
    }
    let end = (rows as usize - 1)
        .checked_mul(p.stride)
        .ok_or(Error::Overflow)?
        .checked_add(row)
        .ok_or(Error::Overflow)?;
    if end > p.bytes.len() {
        return Err(Error::ProposalRowShape);
    }
    Ok(())
}

/// Gather `physical` rows of `row` bytes from `ids` at `p.stride`, zeroing
/// the padding tail (proposal_row_storage.zig:83 copy). Upstream allocates
/// 16-byte aligned bytes for the GPU owners; safe Rust returns ordinary
/// owned bytes.
fn copy(p: Plane<'_>, ids: &[u32], row: usize, physical: u32) -> Result<Vec<u8>, Error> {
    let len = (physical as usize)
        .checked_mul(row)
        .ok_or(Error::Overflow)?;
    if ids.len() > physical as usize {
        return Err(Error::ProposalRowShape);
    }
    let mut out = vec![0u8; len];
    if row > 0 {
        for (i, &id) in ids.iter().enumerate() {
            let start = (id as usize)
                .checked_mul(p.stride)
                .ok_or(Error::Overflow)?;
            let end = start.checked_add(row).ok_or(Error::Overflow)?;
            let src = p.bytes.get(start..end).ok_or(Error::ProposalRowShape)?;
            let at = i * row;
            out[at..at + row].copy_from_slice(src);
        }
    }
    Ok(out)
}

/// Gathered, owned proposal rows (proposal_row_storage.zig:89 Owned).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Owned {
    pub ids: Vec<u32>,
    pub codes: Vec<u8>,
    pub scales: Vec<u8>,
    pub biases: Vec<u8>,
    pub vocab: u32,
    pub hidden: u32,
    pub bits: u8,
    pub group: u32,
    pub storage: Storage,
    pub recipe: Recipe,
    pub physical: u32,
    pub fingerprint: [u8; 32],
    pub queue: u64,
    pub tied: bool,
    pub output_f32: bool,
}

impl Owned {
    /// The pack-only metadata view over these owned rows
    /// (the `Shape` half of proposal_row_storage.zig:113 scores).
    #[must_use]
    pub fn shape(&self) -> Shape<'_> {
        Shape {
            dtype: if self.output_f32 { Dtype::F32 } else { Dtype::Bf16 },
            vocab: self.vocab,
            logical: self.ids.len() as u32,
            stride: self.physical,
            ids: Some(&self.ids),
        }
    }

    /// Existing affine_mm pipelines only, under the same stored format and
    /// numerical recipe as the full head (proposal_row_storage.zig:117
    /// affine). The caller's `dense` receives the owned rows and `rows` after
    /// the exact upstream validation.
    ///
    /// # Errors
    /// [`Error::ProposalBasisUnsupported`] unless this is an affine-matrix
    /// pipeline with matching format, a 32/64 group, a physical row count
    /// divisible by 64, and a positive `rows`.
    pub fn affine<F>(
        &self,
        format_bits: u8,
        format_group: u32,
        format_out_f32: bool,
        rows: u32,
        dense: F,
    ) -> Result<(), Error>
    where
        F: FnOnce(&Owned, u32),
    {
        if self.storage != Storage::Affine
            || self.recipe != Recipe::AffineMm
            || format_bits != self.bits
            || format_group != self.group
            || format_out_f32 != self.output_f32
            || (self.group != 32 && self.group != 64)
            || self.physical % 64 != 0
            || rows == 0
        {
            return Err(Error::ProposalBasisUnsupported);
        }
        dense(self, rows);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::proposal_legacy;
    use crate::proposal_vocab::SourceKind;

    fn layout(format: &str, group: u32) -> proposal_legacy::Layout {
        proposal_legacy::Layout {
            vocab: 6,
            hidden: 64,
            format: format.to_owned(),
            group,
            scale_recipe: "test".to_owned(),
        }
    }

    fn filled(len: usize, base: u8) -> Vec<u8> {
        (0..len).map(|i| base.wrapping_add(i as u8)).collect()
    }

    /// Port-added: affine extraction gathers the artifact's exact stored rows
    /// in logical order, pads to the tile with zeros, carries every owner
    /// field, and prices exactly the bytes it will own.
    #[test]
    fn affine_extract_gathers_exact_rows_and_pads_to_the_tile() {
        let artifact =
            proposal_legacy::artifact(&[1, 3, 5], &layout("affine4", 32)).unwrap();
        let row = 64usize * 4 / 8; // 32
        let side = (64 / 32) * 2; // 4
        let codes = filled(6 * row, 0x10);
        let scales = filled(6 * side, 0x40);
        let biases = filled(6 * side, 0x80);
        let mut source = Source::new(
            artifact.identity().clone(),
            Storage::Affine,
            Recipe::QlinearDecode,
            Plane { bytes: &codes, stride: row },
        );
        source.scales = Plane { bytes: &scales, stride: side };
        source.biases = Plane { bytes: &biases, stride: side };
        source.scale_dtype = SideDtype::Bf16;
        source.bias_dtype = SideDtype::Bf16;
        source.queue = 7;
        source.tied = true;
        source.output_f32 = true;

        let price = source.price(&artifact, 2).unwrap();
        assert_eq!(price, 4 * (row + 2 * side) + 3 * 4);
        assert_eq!(
            source.extract(&artifact, 2, price - 1),
            Err(Error::ProposalRowBudget)
        );
        let owned = source.extract(&artifact, 2, price).unwrap();
        assert_eq!(owned.ids, vec![1, 3, 5]);
        assert_eq!(owned.physical, 4);
        assert_eq!(owned.codes.len(), 4 * row);
        assert_eq!(&owned.codes[..row], &codes[row..][..row]);
        assert_eq!(&owned.codes[row..2 * row], &codes[3 * row..][..row]);
        assert_eq!(&owned.codes[2 * row..3 * row], &codes[5 * row..][..row]);
        assert!(owned.codes[3 * row..].iter().all(|b| *b == 0));
        assert_eq!(&owned.scales[..side], &scales[side..][..side]);
        assert_eq!(&owned.scales[2 * side..3 * side], &scales[5 * side..][..side]);
        assert!(owned.scales[3 * side..].iter().all(|b| *b == 0));
        assert_eq!(&owned.biases[..side], &biases[side..][..side]);
        assert!(owned.biases[3 * side..].iter().all(|b| *b == 0));
        assert_eq!(
            (owned.vocab, owned.hidden, owned.bits, owned.group),
            (6, 64, 4, 32)
        );
        assert_eq!((owned.storage, owned.recipe), (Storage::Affine, Recipe::QlinearDecode));
        assert_eq!(owned.fingerprint, artifact.fingerprint);
        assert_eq!((owned.queue, owned.tied, owned.output_f32), (7, true, true));
        let view = owned.shape();
        assert_eq!(view, Shape {
            dtype: Dtype::F32,
            vocab: 6,
            logical: 3,
            stride: 4,
            ids: Some(&[1, 3, 5]),
        });
    }

    /// Port-added: bf16 storage has no side planes, accepts only the exact
    /// bf16 format, and fills the padding rows; a legacy affine7 basis is
    /// accepted while a calibrated affine7 basis is not.
    #[test]
    fn bf16_and_legacy_affine_basis_rules() {
        let artifact =
            proposal_legacy::artifact(&[0, 2], &layout("bf16", 0)).unwrap();
        let row = 64usize * 2;
        let codes = filled(6 * row, 0x20);
        let source = Source::new(
            artifact.identity().clone(),
            Storage::Bf16,
            Recipe::QlinearPrompt,
            Plane { bytes: &codes, stride: row },
        );
        let owned = source.extract(&artifact, 4, source.price(&artifact, 4).unwrap()).unwrap();
        assert_eq!(owned.physical, 4);
        assert_eq!(owned.bits, 16);
        assert_eq!(&owned.codes[..row], &codes[..row]);
        assert_eq!(&owned.codes[row..2 * row], &codes[2 * row..][..row]);
        assert!(owned.codes[2 * row..].iter().all(|b| *b == 0));
        assert!(owned.scales.is_empty() && owned.biases.is_empty());

        let mut with_side = source.clone();
        with_side.scales = Plane { bytes: &[1], stride: 1 };
        assert_eq!(with_side.price(&artifact, 1), Err(Error::ProposalRowShape));
        let mut wrong_format = source.clone();
        wrong_format.identity.format = "f16".to_owned();
        assert_eq!(
            wrong_format.price(&artifact, 1),
            Err(Error::ProposalIdentityMismatch)
        );
        let wrong_bf16 = proposal_legacy::artifact(&[0, 2], &layout("f16", 0)).unwrap();
        let src = Source::new(
            wrong_bf16.identity().clone(),
            Storage::Bf16,
            Recipe::QlinearDecode,
            Plane {
                bytes: &codes,
                stride: row,
            },
        );
        assert_eq!(
            src.price(&wrong_bf16, 1),
            Err(Error::ProposalBasisUnsupported)
        );
        let grouped_bf16 =
            proposal_legacy::artifact(&[0, 2], &layout("bf16", 32)).unwrap();
        let src = Source::new(
            grouped_bf16.identity().clone(),
            Storage::Bf16,
            Recipe::QlinearDecode,
            Plane {
                bytes: &codes,
                stride: row,
            },
        );
        assert_eq!(
            src.price(&grouped_bf16, 1),
            Err(Error::ProposalBasisUnsupported)
        );
        // A legacy artifact's own identity is the only one that matches;
        // affine7 is allowed only for legacy provenance.
        let legacy7 =
            proposal_legacy::artifact(&[0, 2], &layout("affine7", 32)).unwrap();
        let row7 = 64usize * 7 / 8;
        let side7 = 4usize;
        let c7 = filled(6 * row7, 1);
        let s7 = filled(6 * side7, 1);
        let b7 = filled(6 * side7, 1);
        let mut src7 = Source::new(
            legacy7.identity().clone(),
            Storage::Affine,
            Recipe::QlinearDecode,
            Plane { bytes: &c7, stride: row7 },
        );
        src7.scale_dtype = SideDtype::Bf16;
        src7.bias_dtype = SideDtype::Bf16;
        src7.scales = Plane { bytes: &s7, stride: side7 };
        src7.biases = Plane { bytes: &b7, stride: side7 };
        assert!(src7.price(&legacy7, 1).is_ok());
        let mut calibrated = legacy7.clone();
        calibrated.document.provenance.source_kind = SourceKind::CommittedResponseIds;
        assert_eq!(
            src7.price(&calibrated, 1),
            Err(Error::ProposalBasisUnsupported)
        );
    }

    /// Port-added: placement, basis, plane shape and tile refusals keep the
    /// upstream names and happen before any gather.
    #[test]
    fn storage_validation_refusals() {
        let artifact =
            proposal_legacy::artifact(&[1, 3, 5], &layout("affine4", 32)).unwrap();
        let row = 32usize;
        let side = 4usize;
        let codes = filled(6 * row, 0);
        let scales = filled(6 * side, 0);
        let biases = filled(6 * side, 0);
        let mut source = Source::new(
            artifact.identity().clone(),
            Storage::Affine,
            Recipe::QlinearDecode,
            Plane { bytes: &codes, stride: row },
        );
        source.scale_dtype = SideDtype::Bf16;
        source.bias_dtype = SideDtype::Bf16;
        source.scales = Plane { bytes: &scales, stride: side };
        source.biases = Plane { bytes: &biases, stride: side };

        let mut wrong_identity = source.clone();
        wrong_identity.identity.hidden = 128;
        assert_eq!(wrong_identity.price(&artifact, 1), Err(Error::ProposalIdentityMismatch));

        let mut ranked = source.clone();
        ranked.ranks = 2;
        assert_eq!(ranked.price(&artifact, 1), Err(Error::ProposalPlacementUnsupported));

        let mut unsupported_storage = source.clone();
        unsupported_storage.storage = Storage::Unsupported;
        assert_eq!(
            unsupported_storage.price(&artifact, 1),
            Err(Error::ProposalBasisUnsupported)
        );
        let mut unsupported_recipe = source.clone();
        unsupported_recipe.recipe = Recipe::Unsupported;
        assert_eq!(
            unsupported_recipe.price(&artifact, 1),
            Err(Error::ProposalBasisUnsupported)
        );

        let mut wrong_side_dtype = source.clone();
        wrong_side_dtype.scale_dtype = SideDtype::F16;
        assert_eq!(
            wrong_side_dtype.price(&artifact, 1),
            Err(Error::ProposalBasisUnsupported)
        );

        let mut bad_format = source.clone();
        for format in ["affine9", "affineX", "dense4"] {
            let mut matched = artifact.clone();
            bad_format.identity.format = format.to_owned();
            matched.document.identity.format = format.to_owned();
            assert_eq!(
                bad_format.price(&matched, 1),
                Err(Error::ProposalBasisUnsupported)
            );
        }

        let mut group_zero = source.clone();
        let mut art_group_zero = artifact.clone();
        group_zero.identity.group = 0;
        art_group_zero.document.identity.group = 0;
        assert_eq!(
            group_zero.price(&art_group_zero, 1),
            Err(Error::ProposalBasisUnsupported)
        );
        let mut uneven_group = source.clone();
        let mut art_uneven_group = artifact.clone();
        uneven_group.identity.group = 48;
        art_uneven_group.document.identity.group = 48;
        assert_eq!(
            uneven_group.price(&art_uneven_group, 1),
            Err(Error::ProposalBasisUnsupported)
        );

        // An affine row width that is not whole bytes refuses the row shape.
        let mut odd_hidden = source.clone();
        let mut art_odd_hidden = artifact.clone();
        odd_hidden.identity.hidden = 3;
        odd_hidden.identity.group = 1;
        art_odd_hidden.document.identity.hidden = 3;
        art_odd_hidden.document.identity.group = 1;
        assert_eq!(
            odd_hidden.price(&art_odd_hidden, 1),
            Err(Error::ProposalRowShape)
        );

        let mut short_codes = source.clone();
        short_codes.codes = Plane { bytes: &codes[..codes.len() - 1], stride: row };
        assert_eq!(short_codes.price(&artifact, 1), Err(Error::ProposalRowShape));
        let mut narrow_stride = source.clone();
        narrow_stride.codes = Plane { bytes: &codes, stride: row - 1 };
        assert_eq!(narrow_stride.price(&artifact, 1), Err(Error::ProposalRowShape));
        let mut short_scales = source.clone();
        short_scales.scales = Plane { bytes: &scales[..scales.len() - 1], stride: side };
        assert_eq!(short_scales.price(&artifact, 1), Err(Error::ProposalRowShape));
        let mut short_biases = source.clone();
        short_biases.biases = Plane { bytes: &biases[..biases.len() - 1], stride: side };
        assert_eq!(short_biases.price(&artifact, 1), Err(Error::ProposalRowShape));

        assert_eq!(source.price(&artifact, 0), Err(Error::InvalidTile));

        let mut zero_vocab = source.clone();
        let mut art_zero_vocab = artifact.clone();
        zero_vocab.identity.vocab = 0;
        art_zero_vocab.document.identity.vocab = 0;
        assert_eq!(
            zero_vocab.price(&art_zero_vocab, 1),
            Err(Error::ProposalRowShape)
        );
    }

    /// Port-added: the affine dispatch guard accepts only the exact stored
    /// affine_mm geometry and hands the validated rows to the caller's dense.
    #[test]
    fn owned_affine_dispatch_validates_exact_format_and_geometry() {
        let artifact =
            proposal_legacy::artifact(&[1, 3, 5], &layout("affine4", 32)).unwrap();
        let row = 32usize;
        let side = 4usize;
        let codes = filled(6 * row, 0);
        let scales = filled(6 * side, 0);
        let biases = filled(6 * side, 0);
        let mut source = Source::new(
            artifact.identity().clone(),
            Storage::Affine,
            Recipe::AffineMm,
            Plane { bytes: &codes, stride: row },
        );
        source.scale_dtype = SideDtype::Bf16;
        source.bias_dtype = SideDtype::Bf16;
        source.scales = Plane { bytes: &scales, stride: side };
        source.biases = Plane { bytes: &biases, stride: side };
        // Tile 64 pads three rows to 64 so the physical % 64 gate passes.
        let owned = source.extract(&artifact, 64, source.price(&artifact, 64).unwrap()).unwrap();
        assert_eq!(owned.physical, 64);
        let mut seen = None;
        owned
            .affine(4, 32, false, 3, |rows, n| seen = Some((rows.physical, rows.hidden, n)))
            .unwrap();
        assert_eq!(seen, Some((64, 64, 3)));
        assert_eq!(
            owned.affine(3, 32, false, 3, |_, _| panic!("dense must not run")),
            Err(Error::ProposalBasisUnsupported)
        );
        assert_eq!(
            owned.affine(4, 64, false, 3, |_, _| panic!("dense must not run")),
            Err(Error::ProposalBasisUnsupported)
        );
        assert_eq!(
            owned.affine(4, 32, true, 3, |_, _| panic!("dense must not run")),
            Err(Error::ProposalBasisUnsupported)
        );
        assert_eq!(
            owned.affine(4, 32, false, 0, |_, _| panic!("dense must not run")),
            Err(Error::ProposalBasisUnsupported)
        );
        let mut decode = owned.clone();
        decode.recipe = Recipe::QlinearDecode;
        assert_eq!(
            decode.affine(4, 32, false, 3, |_, _| panic!("dense must not run")),
            Err(Error::ProposalBasisUnsupported)
        );
        // Group 64 with matching extraction geometry also dispatches.
        let artifact64 = proposal_legacy::artifact(&[1, 3, 5], &layout("affine4", 64)).unwrap();
        let side64 = 2usize;
        let s64 = filled(6 * side64, 0);
        let b64 = filled(6 * side64, 0);
        let mut src64 = Source::new(
            artifact64.identity().clone(),
            Storage::Affine,
            Recipe::AffineMm,
            Plane { bytes: &codes, stride: row },
        );
        src64.scale_dtype = SideDtype::Bf16;
        src64.bias_dtype = SideDtype::Bf16;
        src64.scales = Plane { bytes: &s64, stride: side64 };
        src64.biases = Plane { bytes: &b64, stride: side64 };
        let owned64 = src64
            .extract(&artifact64, 64, src64.price(&artifact64, 64).unwrap())
            .unwrap();
        owned64.affine(4, 64, false, 1, |_, _| {}).unwrap();
    }
}
