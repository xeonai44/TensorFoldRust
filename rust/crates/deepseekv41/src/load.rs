//! Shared checkpoint admission and host images. Backend resources belong in
//! adapters.
//!
//! Host part of `zig/src/families/deepseek_v41/load.zig` (89 lines): strict
//! [`open`] over [`crate::pack::Pack`] plus the [`projection`] re-export. The
//! three host tests mirror `load.zig` (they overlap the same shared-projection
//! cases in `pack.zig`; both upstream files carry them).

use crate::pack::Pack;
use crate::projection::{self, Projection};

pub use crate::plan::CheckpointPlan;
pub use crate::plan::{self, GroupPlan, NativePlan};
pub use crate::named;
pub use crate::prepared;
pub use crate::stage;

/// The module's refusals.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    CheckpointIndexMismatch,
    Pack(crate::pack::Error),
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::CheckpointIndexMismatch => f.write_str("CheckpointIndexMismatch"),
            Error::Pack(e) => e.fmt(f),
        }
    }
}

impl std::error::Error for Error {}

impl From<crate::pack::Error> for Error {
    fn from(e: crate::pack::Error) -> Self {
        Error::Pack(e)
    }
}

/// Strict production checkpoint admission. [`Pack`] itself also supports
/// partial header inspection (`load.zig:10  pub fn open`).
///
/// # Errors
/// [`Error::CheckpointIndexMismatch`] when an indexed shard is missing or an
/// owner disagrees; pack header errors otherwise.
pub fn open(dir: &std::path::Path) -> Result<Pack, Error> {
    let p = Pack::open(dir)?;
    if p.missing != 0 {
        return Err(Error::CheckpointIndexMismatch);
    }
    for (name, owner) in &p.owner {
        let info = p.get(name).ok_or(Error::CheckpointIndexMismatch)?;
        let file = p
            .files
            .get(info.file as usize)
            .ok_or(Error::CheckpointIndexMismatch)?;
        if file != owner {
            return Err(Error::CheckpointIndexMismatch);
        }
    }
    Ok(p)
}

/// `load.zig:23  pub const Projection` / `projection`.
pub use crate::projection::read as read_projection;

pub type ProjectionAlias = Projection;

/// `load.zig:26  test` helper: the shared projection reader.
///
/// # Errors
/// Any projection refusal.
pub fn projection(p: &Pack, prefix: &str) -> Result<ProjectionAlias, crate::pack::Error> {
    projection::read(p, prefix)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pack::Error as PackError;
    use crate::plan::CheckpointPlan;
    use tensorfold_core::exl3_layout::{Error as Exl3Error, Group};

    /// Mirrors `load.zig:24  test "shared projection requires dense rotation
    /// scales and refuses half-bit groups"`.
    #[test]
    fn shared_projection_requires_dense_rotation_scales_and_refuses_half_bit_groups() {
        let mut p = Pack::new();
        p.add_header(
            "dense",
            "{\"p.weight\":{\"dtype\":\"BF16\",\"shape\":[128,128],\"data_offsets\":[0,32768]}}",
            32768,
        )
        .unwrap();
        assert_eq!(
            Err(PackError::MissingTensor),
            projection(&p, "p").map(|_| ())
        );
        assert_eq!(
            Err(Exl3Error::BadTrellis),
            Group::from_shape(&[8, 8, 8])
        );
    }

    /// Mirrors `load.zig:31  test "shared projection admits packed sign owners
    /// and gives dense siblings precedence"`.
    #[test]
    fn shared_projection_admits_packed_sign_owners_and_gives_dense_siblings_precedence() {
        let image = crate::pack::image(&[
            crate::pack::Spec {
                name: "p.trellis",
                dtype: "I16",
                shape: &[8, 8, 32],
                fill: 0,
            },
            crate::pack::Spec {
                name: "p.su",
                dtype: "I16",
                shape: &[8],
                fill: 0,
            },
            crate::pack::Spec {
                name: "p.sv",
                dtype: "I16",
                shape: &[8],
                fill: 0,
            },
        ])
        .unwrap();
        let mut p = Pack::new();
        p.add_header_dump("packed", &image).unwrap();
        let packed_plan = CheckpointPlan::init(&p, &["p"]).unwrap();
        let packed_storage = packed_plan.projections[0].storage;
        let Projection::Exl3 { scales, .. } = packed_storage else {
            panic!("expected exl3");
        };
        assert_eq!(p.get("p.su").unwrap(), scales.input);
        assert_eq!(p.get("p.sv").unwrap(), scales.output);
        assert_eq!(
            Err(PackError::UnsupportedPackedScales),
            packed_storage.cuda_group()
        );
        let dense = crate::pack::image(&[
            crate::pack::Spec {
                name: "p.weight",
                dtype: "BF16",
                shape: &[128, 256],
                fill: 0,
            },
            crate::pack::Spec {
                name: "p.suh",
                dtype: "F16",
                shape: &[256],
                fill: 0,
            },
            crate::pack::Spec {
                name: "p.svh",
                dtype: "F16",
                shape: &[128],
                fill: 0,
            },
        ])
        .unwrap();
        let mut both = Pack::new();
        both.add_header_dump("dense", &dense).unwrap();
        let trellis = crate::pack::image(&[crate::pack::Spec {
            name: "p.trellis",
            dtype: "I16",
            shape: &[16, 8, 32],
            fill: 0,
        }])
        .unwrap();
        both.add_header_dump("trellis", &trellis).unwrap();
        let dense_plan = CheckpointPlan::init(&both, &["p"]).unwrap();
        let Projection::Dense {
            weight,
            scales,
            k,
            n,
        } = dense_plan.projections[0].storage
        else {
            panic!("expected dense");
        };
        assert_eq!(256, k);
        assert_eq!(128, n);
        assert_eq!(both.get("p.weight").unwrap(), weight);
        assert_eq!(both.get("p.suh").unwrap(), scales.input);
        assert_eq!(both.get("p.svh").unwrap(), scales.output);
        assert_eq!(
            Err(PackError::UnsupportedDenseProjection),
            dense_plan.projections[0].storage.cuda_group()
        );
    }

    /// Mirrors `load.zig:72  test "odd half-widths require a mul1 marker and
    /// scale pairs cannot be ambiguous"`.
    #[test]
    fn odd_half_widths_require_a_mul1_marker_and_scale_pairs_cannot_be_ambiguous() {
        let data = crate::pack::image(&[
            crate::pack::Spec {
                name: "p.trellis",
                dtype: "I16",
                shape: &[8, 8, 24],
                fill: 0,
            },
            crate::pack::Spec {
                name: "p.suh",
                dtype: "F16",
                shape: &[128],
                fill: 0,
            },
            crate::pack::Spec {
                name: "p.svh",
                dtype: "F16",
                shape: &[128],
                fill: 0,
            },
        ])
        .unwrap();
        let mut p = Pack::new();
        p.add_header_dump("odd", &data).unwrap();
        assert_eq!(Err(PackError::BadMarker), p.codebook("p"));
        assert_eq!(
            Err(PackError::BadMarker),
            projection(&p, "p").map(|_| ())
        );
        let signs = crate::pack::image(&[crate::pack::Spec {
            name: "p.su",
            dtype: "I16",
            shape: &[8],
            fill: 0,
        }])
        .unwrap();
        p.add_header_dump("signs", &signs).unwrap();
        assert_eq!(
            Err(PackError::AmbiguousScales),
            projection(&p, "p").map(|_| ())
        );
    }
}
