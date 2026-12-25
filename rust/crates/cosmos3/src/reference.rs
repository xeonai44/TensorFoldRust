//! FP64 2x2 spatial merge, affine LayerNorm and projection, independent of
//! device accumulation order.
//!
//! Port of `zig/src/families/cosmos3/reference.zig` (58 lines).

use crate::config::Config;
use crate::weights::{value, Weights};

/// Why the reference projection was refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Config(crate::config::Error),
    Weights(crate::weights::Error),
    InputShape,
    OutputShape,
    Aliasing,
    NonFiniteInput,
}

impl From<crate::config::Error> for Error {
    fn from(e: crate::config::Error) -> Error {
        Error::Config(e)
    }
}

impl From<crate::weights::Error> for Error {
    fn from(e: crate::weights::Error) -> Error {
        Error::Weights(e)
    }
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Config(e) => e.fmt(f),
            Error::Weights(e) => e.fmt(f),
            Error::InputShape => f.write_str("InputShape"),
            Error::OutputShape => f.write_str("OutputShape"),
            Error::Aliasing => f.write_str("Aliasing"),
            Error::NonFiniteInput => f.write_str("NonFiniteInput"),
        }
    }
}

impl std::error::Error for Error {}

fn at(input: &[f64], cols: usize, width: usize, row: usize, col: usize, feature: usize) -> f64 {
    let patch = feature / width;
    input[((row + patch / 2) * cols + col + patch % 2) * width + feature % width]
}

fn overlaps(a: (usize, usize), b: (usize, usize)) -> bool {
    if a.1 == 0 || b.1 == 0 {
        return false;
    }
    a.0 < b.0 + b.1 && b.0 < a.0 + a.1
}

/// Upstream: `reference.zig:15  pub fn project`.
///
/// # Errors
/// The geometry, weight, shape, aliasing or finiteness refusals.
#[allow(clippy::too_many_arguments)]
pub fn project(
    c: &Config,
    w: &Weights<'_>,
    input: &[f64],
    rows: usize,
    cols: usize,
    output: &mut [f64],
) -> Result<(), Error> {
    let tokens = c.image_tokens(rows, cols)?;
    w.validate(c)?;
    let patches = rows.checked_mul(cols).ok_or(Error::InputShape)?;
    let expected = patches
        .checked_mul(c.vision.hidden)
        .ok_or(Error::InputShape)?;
    let out_len = tokens
        .checked_mul(c.text.hidden)
        .ok_or(Error::OutputShape)?;
    if input.len() != expected || output.len() != out_len {
        return Err(Error::InputShape);
    }
    // Rust's slicing rules already reject overlapping borrows, but the reference
    // keeps upstream's explicit alias guard for raw-backed callers.
    let input_span = (input.as_ptr() as usize, size_of_val(input));
    let out_span = (output.as_ptr() as usize, size_of_val(output));
    if overlaps(input_span, out_span) {
        return Err(Error::Aliasing);
    }
    for bytes in [
        w.norm_weight.bytes,
        w.norm_bias.bytes,
        w.projection.bytes,
        w.bias.bytes,
    ] {
        if overlaps((bytes.as_ptr() as usize, bytes.len()), out_span) {
            return Err(Error::Aliasing);
        }
    }
    for &v in input {
        if !v.is_finite() {
            return Err(Error::NonFiniteInput);
        }
    }
    let merged = c.merged_width()?;
    let norm = c.norm_width()?;
    for r in 0..rows / 2 {
        for col in 0..cols / 2 {
            let row = r * 2;
            let column = col * 2;
            let token = r * (cols / 2) + col;
            for out in 0..c.text.hidden {
                let mut sum = value(&w.bias, out);
                for group in 0..merged / norm {
                    let mut mean: f64 = 0.0;
                    for i in 0..norm {
                        mean += at(input, cols, c.vision.hidden, row, column, group * norm + i);
                    }
                    mean /= norm as f64;
                    let mut variance: f64 = 0.0;
                    for i in 0..norm {
                        let delta = at(input, cols, c.vision.hidden, row, column, group * norm + i)
                            - mean;
                        variance += delta * delta;
                    }
                    variance /= norm as f64;
                    let inv = 1.0 / (variance + c.eps).sqrt();
                    for i in 0..norm {
                        let feature = group * norm + i;
                        let normalized =
                            (at(input, cols, c.vision.hidden, row, column, feature) - mean) * inv;
                        let affine = normalized * value(&w.norm_weight, i) + value(&w.norm_bias, i);
                        sum += affine * value(&w.projection, out * merged + feature);
                    }
                }
                output[token * c.text.hidden + out] = sum;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{Config, NormSite, Text, Vision};
    use crate::weights::{load, Error as WError, Names, Source, Tensor};
    use tensorfold_safetensors::DType;

    const BASE: Config = Config {
        text: Text {
            hidden: 2,
            intermediate: 8,
            layers: 28,
            heads: 1,
            kv_heads: 1,
            head_dim: 2,
            vocab: 16,
        },
        vision: Vision {
            hidden: 1,
            intermediate: 4,
            layers: 1,
            heads: 1,
            patch: 2,
        },
        norm_site: NormSite::Merged,
        eps: 1e-5,
    };

    struct OwnedF64 {
        bytes: Vec<u8>,
        shape: Vec<usize>,
    }

    impl OwnedF64 {
        fn new(values: &[f64], shape: &[usize]) -> OwnedF64 {
            let mut bytes = Vec::with_capacity(values.len() * 8);
            for v in values {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            OwnedF64 {
                bytes,
                shape: shape.to_vec(),
            }
        }
        fn tensor(&self) -> Tensor<'_> {
            Tensor {
                dtype: DType::F64,
                shape: &self.shape,
                bytes: &self.bytes,
            }
        }
    }

    struct SourceTensors<'a> {
        tensors: [Tensor<'a>; 4],
    }

    impl Source for SourceTensors<'_> {
        fn get(&self, name: &str) -> Option<Tensor<'_>> {
            for (key, i) in [
                ("norm.scale", 0usize),
                ("norm.bias", 1),
                ("proj.weight", 2),
                ("proj.bias", 3),
            ] {
                if name == key {
                    return Some(self.tensors[i]);
                }
            }
            None
        }
    }

    const NAMES: Names = Names {
        norm_weight: "norm.scale",
        norm_bias: "norm.bias",
        projection: "proj.weight",
        bias: "proj.bias",
    };

    /// Mirrors host_test.zig:31.
    #[test]
    fn cosmos3_geometry_checks_text_grouping_and_even_variable_patch_grids() {
        BASE.validate().unwrap();
        assert_eq!(6, BASE.image_tokens(4, 6).unwrap());
        assert_eq!(
            BASE.image_tokens(3, 6).unwrap_err(),
            crate::config::Error::PatchGrid
        );
        assert_eq!(
            BASE.image_tokens(0, 6).unwrap_err(),
            crate::config::Error::PatchGrid
        );
        let mut bad = BASE;
        bad.text.layers = 27;
        assert_eq!(
            bad.validate().unwrap_err(),
            crate::config::Error::TextGeometry
        );
        bad = BASE;
        bad.text.kv_heads = 2;
        assert_eq!(
            bad.validate().unwrap_err(),
            crate::config::Error::TextGeometry
        );
        bad = BASE;
        bad.eps = f64::INFINITY;
        assert_eq!(
            bad.validate().unwrap_err(),
            crate::config::Error::NormEpsilon
        );
    }

    /// Mirrors host_test.zig:47.
    #[test]
    fn cosmos3_merge_uses_row_major_2x2_neighborhoods_and_layernorm_bias() {
        let nw = OwnedF64::new(&[1.0, 2.0, 3.0, 4.0], &[4]);
        let nb = OwnedF64::new(&[0.5, -0.25, 0.125, -0.5], &[4]);
        let pw = OwnedF64::new(&[1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0], &[2, 4]);
        let pb = OwnedF64::new(&[0.75, -0.5], &[2]);
        let source = SourceTensors {
            tensors: [nw.tensor(), nb.tensor(), pw.tensor(), pb.tensor()],
        };
        let w = load(&BASE, &source, &NAMES).unwrap();
        let image = [1.0f64, 2.0, 10.0, 20.0, 3.0, 4.0, 30.0, 40.0];
        let mut output = [0f64; 4];
        project(&BASE, &w, &image, 2, 4, &mut output).unwrap();
        let inv = 1.0 / (1.25 + BASE.eps).sqrt();
        assert!(((-1.5 * inv) + 1.25 - output[0]).abs() < 1e-12);
        assert!(((-0.5 * inv) * 2.0 - 0.75 - output[1]).abs() < 1e-12);
        let second = 1.0 / (125.0 + BASE.eps).sqrt();
        assert!(((-15.0 * second) + 1.25 - output[2]).abs() < 1e-12);
        assert!(((-5.0 * second) * 2.0 - 0.75 - output[3]).abs() < 1e-12);
        let shifted: Vec<f64> = image.iter().map(|v| v + 100.0).collect();
        let mut shifted_output = [0f64; 4];
        project(&BASE, &w, &shifted, 2, 4, &mut shifted_output).unwrap();
        assert_eq!(output, shifted_output);
        let pw_bad = OwnedF64::new(&[1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0], &[4, 2]);
        let bad = SourceTensors {
            tensors: [nw.tensor(), nb.tensor(), pw_bad.tensor(), pb.tensor()],
        };
        assert_eq!(
            load(&BASE, &bad, &NAMES).unwrap_err(),
            WError::TensorShape
        );
        let duplicate = Names {
            bias: NAMES.norm_bias,
            ..NAMES
        };
        assert_eq!(
            load(&BASE, &source, &duplicate).unwrap_err(),
            WError::TensorNames
        );
        let missing = Names {
            projection: "absent.weight",
            ..NAMES
        };
        assert_eq!(
            load(&BASE, &source, &missing).unwrap_err(),
            WError::MissingTensor
        );
        let mut bad_dtype = SourceTensors {
            tensors: [nw.tensor(), nb.tensor(), pw.tensor(), pb.tensor()],
        };
        bad_dtype.tensors[0].dtype = DType::U64;
        assert_eq!(
            load(&BASE, &bad_dtype, &NAMES).unwrap_err(),
            WError::TensorDtype
        );
        let short_shape = OwnedF64::new(&[1.0], &[4]);
        let mut short = SourceTensors {
            tensors: [short_shape.tensor(), nb.tensor(), pw.tensor(), pb.tensor()],
        };
        short.tensors[0].bytes = &short.tensors[0].bytes[..8];
        assert_eq!(
            load(&BASE, &short, &NAMES).unwrap_err(),
            WError::TensorShape
        );
        let nonfinite = OwnedF64::new(&[1.0, 2.0, 3.0, f64::INFINITY], &[4]);
        let bad_nf = SourceTensors {
            tensors: [nonfinite.tensor(), nb.tensor(), pw.tensor(), pb.tensor()],
        };
        assert_eq!(
            load(&BASE, &bad_nf, &NAMES).unwrap_err(),
            WError::NonFiniteWeight
        );
    }

    /// Mirrors host_test.zig:89.
    #[test]
    fn cosmos3_patch_normalization_is_explicit_and_malformed_inputs_never_write_output() {
        let mut c = BASE;
        c.norm_site = NormSite::Patch;
        let nw = OwnedF64::new(&[2.0], &[1]);
        let nb = OwnedF64::new(&[3.0], &[1]);
        let pw = OwnedF64::new(&[1.0, 1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0], &[2, 4]);
        let pb = OwnedF64::new(&[0.0, 0.0], &[2]);
        let source = SourceTensors {
            tensors: [nw.tensor(), nb.tensor(), pw.tensor(), pb.tensor()],
        };
        let w = load(&c, &source, &NAMES).unwrap();
        let mut output = [1234f64; 2];
        project(&c, &w, &[1.0, 2.0, 3.0, 4.0], 2, 2, &mut output).unwrap();
        assert_eq!([12.0, 3.0], output);
        output = [1234f64; 2];
        assert_eq!(
            project(&c, &w, &[1.0, 2.0, 3.0], 2, 2, &mut output).unwrap_err(),
            Error::InputShape
        );
        assert_eq!([1234f64; 2], output);
        assert_eq!(
            project(&c, &w, &[1.0, 2.0, 3.0, f64::NAN], 2, 2, &mut output).unwrap_err(),
            Error::NonFiniteInput
        );
        assert_eq!([1234f64; 2], output);
    }

    /// Mirrors host_test.zig:108.
    #[test]
    fn cosmos3_source_scalar_conversion_preserves_little_endian_f32_bf16_and_f16_values() {
        let cases: [(DType, &[u8], f64); 3] = [
            (DType::F32, &[0, 0, 0xc0, 0xbf], -1.5),
            (DType::BF16, &[0xc0, 0xbf], -1.5),
            (DType::F16, &[0, 0xbe], -1.5),
        ];
        for (dtype, bytes, want) in cases {
            let source = Tensor {
                dtype,
                shape: &[1],
                bytes,
            };
            assert_eq!(want, value(&source, 0));
        }
    }
}
