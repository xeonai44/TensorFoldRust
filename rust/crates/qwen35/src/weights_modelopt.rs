//! ModelOpt's weight-only formats, NVFP4 and FP8, kept as stored with a
//! product kernel decoding each in flight.
//!
//! Port of `zig/src/families/qwen3_5/weights/modelopt.zig:14-36, 55-76` (the
//! algorithm detection and the stored FP8 read). The NVFP4 read waits on a
//! table-as-store bridge: the core reader asks a `Store` by shared reference,
//! while the table marks tensors used through `&mut self`.

use tensorfold_core::modelopt::Why;
use tensorfold_core::quant::convert;
use tensorfold_safetensors::DType;

use crate::host::{Projection, StoredFp8};
use crate::table::Table;

/// Inputs sharing one NVFP4 scale (modelopt.zig:15).
pub use tensorfold_core::quant::nvfp4::GROUP;

/// The ModelOpt algorithms this reader takes (modelopt.zig:21).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Algo {
    Nvfp4,
    Fp8,
}

/// The family's refusals: the table's and its own word.
#[derive(Debug)]
pub enum Error {
    Table(crate::table::Error),
    Dense(tensorfold_core::quant::dense::DenseError),
    Aggregate(tensorfold_core::quant::aggregate::ReadError),
    Bf16(tensorfold_core::quant::types::Error),
    UnexpectedTensor,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Table(e) => e.fmt(f),
            Error::Dense(e) => e.fmt(f),
            Error::Aggregate(e) => e.fmt(f),
            Error::Bf16(e) => e.fmt(f),
            Error::UnexpectedTensor => f.write_str("UnexpectedTensor"),
        }
    }
}

impl std::error::Error for Error {}

impl From<crate::table::Error> for Error {
    fn from(e: crate::table::Error) -> Self {
        Error::Table(e)
    }
}

/// `key`'s stored algorithm, by the tensors beside it; none when they are not
/// ModelOpt's (modelopt.zig:24 algo).
pub fn algo(t: &Table, key: &str) -> Option<Algo> {
    // upstream formats into a 320-byte buffer and refuses a longer name
    if key.len() + ".weight".len() > 320 || !t.has(&format!("{key}.weight")) {
        return None;
    }
    if t.has(&format!("{key}.weight_scale_2")) {
        return Some(Algo::Nvfp4);
    }
    if t.has(&format!("{key}.weight_scale")) {
        return Some(Algo::Fp8);
    }
    None
}

/// The stored FP8 projection, its refusal kept in `why`
/// (modelopt.zig:55 fp8): E4M3 weights `[N, K]` with one finite f32 scale.
///
/// # Errors
/// [`Error::Table`] for a missing tensor, or [`Error::UnexpectedTensor`] for a
/// bad dtype, rank, scale or a NaN code.
pub fn fp8<'a>(t: &'a Table, key: &str, why: &mut Why) -> Result<StoredFp8<'a>, Error> {
    let wname = format!("{key}.weight");
    let sname = format!("{key}.weight_scale");
    // mark both used (a mutable borrow each), then hold shared views
    t.get(&wname)?;
    t.get(&sname)?;
    let w = t.peek(&wname).ok_or(crate::table::Error::MissingTensor)?;
    let s = t.peek(&sname).ok_or(crate::table::Error::MissingTensor)?;
    if w.dtype != DType::F8E4M3 || w.shape.len() != 2 {
        return refuse(why, &wname, "an FP8 weight is E4M3 [N, K]");
    }
    if s.dtype != DType::F32 {
        return refuse(why, &sname, "FP8's weight scale is F32");
    }
    if s.shape.iter().product::<usize>() != 1 {
        return refuse(
            why,
            &sname,
            "FP8's weight scale is one number a projection, as ModelOpt writes it",
        );
    }
    let one = convert::load(DType::F32, s.data, 0);
    if !one.is_finite() || one == 0.0 {
        return refuse(why, &sname, "FP8's weight scale is zero, infinite or nan");
    }
    if w.data.iter().any(|b| b & 0x7f == 0x7f) {
        return refuse(why, &wname, "an FP8 weight holds an E4M3 nan code");
    }
    // the codes stay as stored; the product kernel decodes them and applies
    // this scale once to its f32 sum
    Ok(StoredFp8 {
        weight: w,
        scale: s,
    })
}

/// `key`'s projection in whichever format its tensors are in: ModelOpt's own
/// (NVFP4 or FP8) when `algo` names one, else the shared readers -- a bf16
/// chat checkpoint's projections read as fp32 dense, and a ModelOpt
/// checkpoint's text layers read dense while its vision tower keeps rocBLAS
/// (projection.zig:60 projection).
///
/// # Errors
/// The ModelOpt read's, the table's, or a format reader's.
pub fn projection<'a>(t: &'a Table, key: &str) -> Result<Projection<'a>, Error> {
    if let Some(what) = algo(t, key) {
        let mut why = Why::default();
        return read(t, key, what, &mut why);
    }
    // a ModelOpt checkpoint's text layers read dense; its vision tower keeps
    // rocBLAS (1,152 x 4,304 is no tile)
    let tower = key.starts_with("model.visual.") || key.starts_with("vision_tower.");
    let bf16 = matches!(t.quant, tensorfold_core::quant::aggregate::Config::Bf16(_));
    if bf16 && t.modelopt && !tower {
        return Ok(Projection::Dense(
            tensorfold_core::quant::dense::read_stored(t, key).map_err(Error::Dense)?,
        ));
    }
    if bf16 && t.widen {
        // the same dtype and rank checks
        let _ = tensorfold_core::quant::bf16::read(t, key).map_err(Error::Bf16)?;
        return Ok(Projection::Dense(
            tensorfold_core::quant::dense::read(t, key).map_err(Error::Dense)?,
        ));
    }
    if bf16 {
        return Ok(Projection::Bf16(
            tensorfold_core::quant::bf16::read(t, key).map_err(Error::Bf16)?,
        ));
    }
    crate::host::read(t, key).map_err(Error::Aggregate)
}

/// `key`'s projection: ModelOpt's NVFP4 and FP8 stay as stored, their kernels
/// decoding in flight (modelopt.zig:39 read).
///
/// # Errors
/// The core reader's or the FP8 checks' refusal.
pub fn read<'a>(
    t: &'a Table,
    key: &str,
    what: Algo,
    why: &mut Why,
) -> Result<Projection<'a>, Error> {
    match what {
        Algo::Nvfp4 => Ok(Projection::Nvfp4(
            tensorfold_core::quant::nvfp4::read(t, key).map_err(|_| Error::UnexpectedTensor)?,
        )),
        Algo::Fp8 => Ok(Projection::Fp8(fp8(t, key, why)?)),
    }
}

fn refuse<T>(why: &mut Why, key: &str, what: &str) -> Result<T, Error> {
    why.set(format!("{key}: {what}"));
    Err(Error::UnexpectedTensor)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tensorfold_core::checkpoint_fixture::{self, Entry as FixtureEntry};

    fn temp_dir(tag: &str) -> std::path::PathBuf {
        let d = std::env::temp_dir().join(format!("fz-wmodelopt-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn table(
        d: &std::path::Path,
        entries: &[FixtureEntry<'_>],
        quant: tensorfold_core::quant::aggregate::Config,
    ) -> Table {
        let path = d.join("model.safetensors");
        checkpoint_fixture::write(&path, entries).unwrap();
        Table::open(&[path.to_str().unwrap().to_owned()], "", quant).unwrap()
    }

    /// The algorithm comes from the tensors beside the weight: a second scale
    /// means NVFP4, one scale FP8, none neither (modelopt.zig:24).
    #[test]
    fn the_algorithm_is_read_from_the_tensors_beside_the_weight() {
        let d = temp_dir("algo");
        let bytes = [0u8; 4];
        let t = table(
            &d,
            &[
                FixtureEntry {
                    name: "a.weight",
                    dtype: "F8_E4M3",
                    shape: &[2, 2],
                    bytes: &bytes,
                },
                FixtureEntry {
                    name: "a.weight_scale",
                    dtype: "F32",
                    shape: &[1],
                    bytes: &[0; 4],
                },
                FixtureEntry {
                    name: "b.weight",
                    dtype: "F8_E4M3",
                    shape: &[2, 2],
                    bytes: &bytes,
                },
                FixtureEntry {
                    name: "b.weight_scale_2",
                    dtype: "F32",
                    shape: &[1],
                    bytes: &[0; 4],
                },
            ],
            tensorfold_core::quant::aggregate::Config::Bf16(()),
        );
        assert_eq!(algo(&t, "a"), Some(Algo::Fp8));
        assert_eq!(algo(&t, "b"), Some(Algo::Nvfp4));
        assert_eq!(algo(&t, "c"), None);
        std::fs::remove_dir_all(&d).unwrap();
    }

    /// The stored FP8 read keeps the codes and the one scale, refusing a
    /// zero scale, a NaN code and a bad dtype by name (modelopt.zig:55).
    #[test]
    fn the_stored_fp8_read_checks_its_scale_and_codes() {
        let d = temp_dir("fp8");
        let codes = [0x01u8, 0x02, 0x03, 0x04];
        let one = 2.0f32.to_le_bytes();
        let t = table(
            &d,
            &[
                FixtureEntry {
                    name: "x.weight",
                    dtype: "F8_E4M3",
                    shape: &[2, 2],
                    bytes: &codes,
                },
                FixtureEntry {
                    name: "x.weight_scale",
                    dtype: "F32",
                    shape: &[1],
                    bytes: &one,
                },
                FixtureEntry {
                    name: "zero.weight",
                    dtype: "F8_E4M3",
                    shape: &[2, 2],
                    bytes: &codes,
                },
                FixtureEntry {
                    name: "zero.weight_scale",
                    dtype: "F32",
                    shape: &[1],
                    bytes: &[0; 4],
                },
                FixtureEntry {
                    name: "nan.weight",
                    dtype: "F8_E4M3",
                    shape: &[2, 2],
                    bytes: &[0x01, 0x7f, 0x03, 0x04],
                },
                FixtureEntry {
                    name: "nan.weight_scale",
                    dtype: "F32",
                    shape: &[1],
                    bytes: &one,
                },
            ],
            tensorfold_core::quant::aggregate::Config::Bf16(()),
        );
        let t = t;
        let mut why = Why::default();
        let p = fp8(&t, "x", &mut why).unwrap();
        assert_eq!(p.weight.data, codes);
        assert_eq!(convert::load(DType::F32, p.scale.data, 0), 2.0);
        let mut why = Why::default();
        assert!(matches!(
            fp8(&t, "zero", &mut why),
            Err(Error::UnexpectedTensor)
        ));
        assert!(why.text().contains("zero, infinite or nan"));
        let mut why = Why::default();
        assert!(matches!(
            fp8(&t, "nan", &mut why),
            Err(Error::UnexpectedTensor)
        ));
        assert!(why.text().contains("E4M3 nan code"));
        std::fs::remove_dir_all(&d).unwrap();
    }

    /// The whole projection picks each format: bf16, MLX affine, or ModelOpt's
    /// stored FP8 (projection.zig:60).
    #[test]
    fn the_projection_reads_each_format() {
        use crate::host::Projection;
        use tensorfold_core::quant::aggregate;

        // bf16
        let d = temp_dir("proj-bf16");
        let bytes = [0u8; 8];
        let t = table(
            &d,
            &[FixtureEntry {
                name: "x.weight",
                dtype: "BF16",
                shape: &[2, 2],
                bytes: &bytes,
            }],
            aggregate::Config::Bf16(()),
        );
        assert!(matches!(projection(&t, "x"), Ok(Projection::Bf16(_))));
        std::fs::remove_dir_all(&d).unwrap();

        // MLX affine: 4/32 means four words a scale column
        let d = temp_dir("proj-mlx");
        let words = [0u8; 32];
        let table_bytes = [0u8; 4];
        let t = table(
            &d,
            &[
                FixtureEntry {
                    name: "q.weight",
                    dtype: "U32",
                    shape: &[2, 4],
                    bytes: &words,
                },
                FixtureEntry {
                    name: "q.scales",
                    dtype: "BF16",
                    shape: &[2, 1],
                    bytes: &table_bytes,
                },
                FixtureEntry {
                    name: "q.biases",
                    dtype: "BF16",
                    shape: &[2, 1],
                    bytes: &table_bytes,
                },
            ],
            aggregate::Config::Mlx(tensorfold_core::quant::mlx_widths::Config {
                global: tensorfold_core::quant::mlx_widths::Width { bits: 4, group: 32 },
                overrides: std::collections::HashMap::new(),
                modules: std::collections::HashMap::new(),
            }),
        );
        assert!(matches!(projection(&t, "q"), Ok(Projection::Mlx(_))));
        std::fs::remove_dir_all(&d).unwrap();

        // ModelOpt's stored FP8
        let d = temp_dir("proj-fp8");
        let t = table(
            &d,
            &[
                FixtureEntry {
                    name: "f.weight",
                    dtype: "F8_E4M3",
                    shape: &[2, 2],
                    bytes: &[0x01, 0x02, 0x03, 0x04],
                },
                FixtureEntry {
                    name: "f.weight_scale",
                    dtype: "F32",
                    shape: &[1],
                    bytes: &2.0f32.to_le_bytes(),
                },
            ],
            aggregate::Config::Bf16(()),
        );
        assert!(matches!(projection(&t, "f"), Ok(Projection::Fp8(_))));
        std::fs::remove_dir_all(&d).unwrap();
    }
}
