//! Complete checkpoint storage owners. Dense matrices use [N,K]; trellises use
//! [K/16,N/16,words].
//!
//! Port of `zig/src/families/deepseek_v41/projection.zig` (144 lines). The
//! reader keeps the pack's owned [`Info`]s and refuses in the same order.

use tensorfold_core::exl3_layout::{self, Group};
use tensorfold_core::DType;

use crate::pack::{Error, Info, Pack};

/// Upstream: `projection.zig:6  pub const Scale`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Scale {
    pub format: ScaleFormat,
    pub input: Info,
    pub output: Info,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScaleFormat {
    F16,
    PackedSigns,
}

/// Upstream: `projection.zig:7  pub const Projection`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Projection {
    Dense {
        weight: Info,
        scales: Scale,
        k: usize,
        n: usize,
    },
    Exl3 {
        trellis: Info,
        scales: Scale,
        geometry: Group,
        marker: Option<Info>,
    },
    /// The release's dense FP8: E4M3 [N,K] with one E8M0 scale per 32x32 block.
    Fp8Block {
        weight: Info,
        scale: Info,
        k: usize,
        n: usize,
    },
    /// The release's routed experts: I8 [N,K/2] holding two E2M1 codes a byte,
    /// one E8M0 scale per 32 of K.
    Mxfp4 {
        weight: Info,
        scale: Info,
        k: usize,
        n: usize,
    },
    /// The release's Engram table: E4M3 [rows,256] with one E8M0 scale per
    /// row and 32 columns.
    Fp8Rows {
        weight: Info,
        scale: Info,
        k: usize,
        n: usize,
    },
}

impl Projection {
    /// CUDA's current rank image executes only trellises with F16 scales.
    /// Refuse after shared admission (`projection.zig:18  pub fn cudaGroup`).
    ///
    /// # Errors
    /// [`Error::UnsupportedDenseProjection`], [`Error::UnsupportedPackedScales`]
    /// or [`Error::UnsupportedProjection`].
    pub fn cuda_group(self) -> Result<Group, Error> {
        match self {
            Projection::Dense { .. } => Err(Error::UnsupportedDenseProjection),
            Projection::Exl3 {
                scales, geometry, ..
            } => {
                if scales.format == ScaleFormat::F16 {
                    Ok(geometry)
                } else {
                    Err(Error::UnsupportedPackedScales)
                }
            }
            Projection::Fp8Block { .. }
            | Projection::Mxfp4 { .. }
            | Projection::Fp8Rows { .. } => Err(Error::UnsupportedProjection),
        }
    }
}

/// `projection.zig:28  fn scales`.
fn scales(
    p: &Pack,
    prefix: &str,
    k: usize,
    n: usize,
    allow_signs: bool,
) -> Result<Scale, Error> {
    let sh = p.get(&format!("{prefix}.suh"));
    let vh = p.get(&format!("{prefix}.svh"));
    let su = p.get(&format!("{prefix}.su"));
    let sv = p.get(&format!("{prefix}.sv"));
    if (sh.is_some() && su.is_some()) || (vh.is_some() && sv.is_some()) {
        return Err(Error::AmbiguousScales);
    }
    if let (Some(sh), Some(vh)) = (sh, vh) {
        if !sh.is(DType::F16, &[k]) || !vh.is(DType::F16, &[n]) {
            return Err(Error::BadScales);
        }
        return Ok(Scale {
            format: ScaleFormat::F16,
            input: sh,
            output: vh,
        });
    }
    if allow_signs {
        if let (Some(su), Some(sv)) = (su, sv) {
            if k % 16 != 0
                || n % 16 != 0
                || !su.is(DType::I16, &[k / 16])
                || !sv.is(DType::I16, &[n / 16])
            {
                return Err(Error::BadScales);
            }
            return Ok(Scale {
                format: ScaleFormat::PackedSigns,
                input: su,
                output: sv,
            });
        }
    }
    Err(Error::MissingTensor)
}

/// The release's E8M0 scales of `{prefix}` when they have exactly the wanted
/// shape; `None` when they do not (`projection.zig:47  fn releaseScale`).
fn release_scale(p: &Pack, prefix: &str, want: &[usize]) -> Result<Option<Info>, Error> {
    let s = p.scale(prefix).ok_or(Error::MissingTensor)?;
    if !s.is(DType::F8E8M0, want) {
        return Ok(None);
    }
    Ok(Some(s))
}

/// The release's stored weights (`projection.zig:54  fn release`).
fn release(p: &Pack, prefix: &str, w: Info) -> Result<Projection, Error> {
    if w.rank != 2 || w.shape[0] == 0 || w.shape[1] == 0 {
        return Err(Error::UnsupportedProjection);
    }
    let n = w.shape[0];
    let k = w.shape[1];
    match w.dtype {
        DType::F8E4M3 => {
            let blocked = [n.div_ceil(32), k.div_ceil(32)];
            let rows = [n, k.div_ceil(32)];
            if let Some(s) = release_scale(p, prefix, &blocked)? {
                return Ok(Projection::Fp8Block {
                    weight: w,
                    scale: s,
                    k,
                    n,
                });
            }
            if let Some(s) = release_scale(p, prefix, &rows)? {
                return Ok(Projection::Fp8Rows {
                    weight: w,
                    scale: s,
                    k,
                    n,
                });
            }
            Err(Error::BadScales)
        }
        DType::I8 => {
            // two E2M1 codes a byte: the stored width is half the logical K and
            // the scales run one per 32 of it
            if k % 2 != 0 {
                return Err(Error::BadScales);
            }
            let s = release_scale(p, prefix, &[n, k / 16])?.ok_or(Error::BadScales)?;
            Ok(Projection::Mxfp4 {
                weight: w,
                scale: s,
                k: k * 2,
                n,
            })
        }
        _ => Err(Error::UnsupportedProjection),
    }
}

/// Kept dense weights take precedence, matching the Metal matrixAny contract.
/// They still require rotation scales (`projection.zig:77  pub fn read`).
///
/// # Errors
/// Any projection, scale or marker refusal.
pub fn read(p: &Pack, prefix: &str) -> Result<Projection, Error> {
    if let Some(w) = p.get(&format!("{prefix}.weight")) {
        if w.dtype == DType::F8E4M3 || w.dtype == DType::I8 {
            return release(p, prefix, w);
        }
        if w.dtype != DType::BF16 || w.rank != 2 || w.shape[0] == 0 || w.shape[1] == 0 {
            return Err(Error::UnsupportedProjection);
        }
        return Ok(Projection::Dense {
            weight: w,
            k: w.shape[1],
            n: w.shape[0],
            scales: scales(p, prefix, w.shape[1], w.shape[0], false)?,
        });
    }
    read_trellis(p, prefix)
}

/// The trellis groups take precedence: a pack that keeps a dense sibling of
/// `prefix` is still read as `.exl3` (`projection.zig:90  pub fn trellisGroup`).
///
/// # Errors
/// Any projection refusal.
pub fn trellis_group(p: &Pack, prefix: &str) -> Result<Projection, Error> {
    if p.has(&format!("{prefix}.trellis")) {
        return read_trellis(p, prefix);
    }
    read(p, prefix)
}

/// CUDA selects its executable trellis even when the pack also keeps a dense
/// sibling (`projection.zig:96  pub fn cudaGroup`).
///
/// # Errors
/// Any projection refusal.
pub fn cuda_group(p: &Pack, prefix: &str) -> Result<Group, Error> {
    trellis_group(p, prefix)?.cuda_group()
}

/// `projection.zig:100  fn readTrellis`.
fn read_trellis(p: &Pack, prefix: &str) -> Result<Projection, Error> {
    let trellis = p.need(&format!("{prefix}.trellis"))?;
    if trellis.dtype != DType::I16 {
        return Err(Error::BadTrellis);
    }
    let g = Group::from_shape(trellis.dims())?;
    let scale = scales(p, prefix, g.k() as usize, g.n() as usize, true)?;
    // The Metal and CUDA trellis kernels take no bias; refuse a group that
    // carries one rather than drop it.
    if p.has(&format!("{prefix}.bias")) {
        return Err(Error::UnsupportedBias);
    }
    let marker_name = p.marker(prefix)?;
    let marker = match &marker_name {
        Some(name) => Some(p.get(name).ok_or(Error::MissingTensor)?),
        None => None,
    };
    if g.k2() % 2 != 0
        && (marker_name.is_none()
            || !marker_name
                .as_deref()
                .is_some_and(|m| m.ends_with(".mul1")))
    {
        return Err(Error::BadMarker);
    }
    Ok(Projection::Exl3 {
        trellis,
        geometry: g,
        scales: scale,
        marker,
    })
}

const _: () = {
    let _ = exl3_layout::MARKER_MUL1;
};

#[cfg(test)]
mod tests {
    use super::*;

    fn header(entries: &[(&str, &str, &[usize], usize)]) -> String {
        let mut s = String::from("{");
        let mut at = 0usize;
        for (i, (name, dtype, shape, n)) in entries.iter().enumerate() {
            if i > 0 {
                s.push(',');
            }
            let dims = shape
                .iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join(",");
            s.push_str(&format!(
                "\"{name}\":{{\"dtype\":\"{dtype}\",\"shape\":[{dims}],\"data_offsets\":[{at},{}]}}",
                at + n
            ));
            at += n;
        }
        s.push('}');
        s
    }

    /// Mirrors `pack.zig:13  test "shared projection requires dense rotation
    /// scales and refuses half-bit groups"`.
    #[test]
    fn dense_projection_requires_rotation_scales_and_refuses_half_bit_groups() {
        let mut p = Pack::new();
        p.add_header(
            "a",
            &header(&[("p.weight", "BF16", &[128, 128], 32768)]),
            32768,
        )
        .unwrap();
        assert_eq!(Err(Error::MissingTensor), read(&p, "p"));
        assert_eq!(
            Err(exl3_layout::Error::BadTrellis),
            Group::from_shape(&[8, 8, 8])
        );
    }

    /// Mirrors `pack.zig:24  test "shared projection admits packed sign owners
    /// and gives dense siblings precedence"`.
    #[test]
    fn packed_sign_owners_and_dense_siblings_precedence() {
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
        let packed_plan = crate::plan::CheckpointPlan::init(&p, &["p"]).unwrap();
        let packed_storage = packed_plan.projections[0].storage;
        let Projection::Exl3 {
            scales,
            ..
        } = packed_storage
        else {
            panic!("expected exl3");
        };
        assert_eq!(p.get("p.su").unwrap(), scales.input);
        assert_eq!(p.get("p.sv").unwrap(), scales.output);
        assert_eq!(
            Err(Error::UnsupportedPackedScales),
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
        let dense_plan = crate::plan::CheckpointPlan::init(&both, &["p"]).unwrap();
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
            Err(Error::UnsupportedDenseProjection),
            dense_plan.projections[0].storage.cuda_group()
        );
    }

    /// Mirrors `pack.zig:45  test "odd half-widths require a mul1 marker and
    /// scale pairs cannot be ambiguous"`.
    #[test]
    fn odd_half_widths_require_mul1_marker_and_scale_pairs_cannot_be_ambiguous() {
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
        assert_eq!(Err(Error::BadMarker), p.codebook("p"));
        assert_eq!(Err(Error::BadMarker), read(&p, "p"));
        let signs = crate::pack::image(&[crate::pack::Spec {
            name: "p.su",
            dtype: "I16",
            shape: &[8],
            fill: 0,
        }])
        .unwrap();
        p.add_header_dump("signs", &signs).unwrap();
        assert_eq!(Err(Error::AmbiguousScales), read(&p, "p"));
    }
}
